use crate::{
    OutputFrame, VideoTexture, VideoTextureFormat, WgpuConverterInitError,
    device::{ColorRange, ColorSpace},
    parameters::WgpuConverterParameters,
    wgpu_helpers::WgpuSampler,
};

/// Helper that lets you convert [`OutputFrame<VideoTexture>`] into RGBA [`wgpu::Texture`].
/// Use [`WgpuNv12ToRgbaConverter::create_input_bind_group`] to create [`wgpu::BindGroup`] which represents
/// NV12 bind group acceptable by the converter.
pub struct WgpuNv12ToRgbaConverter {
    pipeline: wgpu::RenderPipeline,
    params: WgpuConverterParameters,

    nv12_planes_bgl: wgpu::BindGroupLayout,
    sampler: WgpuSampler,

    device: wgpu::Device,
}

impl WgpuNv12ToRgbaConverter {
    pub fn new(
        device: &wgpu::Device,
        params: WgpuConverterParameters,
    ) -> Result<Self, WgpuConverterInitError> {
        // TODO: support more configurations
        match (params.color_space, params.color_range) {
            (ColorSpace::BT709, ColorRange::Limited) => {}
            _ => return Err(WgpuConverterInitError::OnlyLimitedBT709Supported),
        }

        let nv12_planes_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let sampler = WgpuSampler::new(device);
        let shader_module =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/nv12_to_rgba.wgsl"));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu-video nv12 to rgba converter pipeline layout"),
            bind_group_layouts: &[Some(&nv12_planes_bgl), Some(&sampler.bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gpu-video nv12 to rgba converter pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        Ok(Self {
            pipeline,
            params,
            nv12_planes_bgl,
            sampler,
            device: device.clone(),
        })
    }

    /// Creates [`wgpu::BindGroup`] for [`OutputFrame<VideoTexture>`].
    pub fn create_input_bind_group(
        &self,
        decoded_frame: &OutputFrame<VideoTexture>,
    ) -> Result<wgpu::BindGroup, WgpuConverterInitError> {
        let OutputFrame { data, metadata } = decoded_frame;
        if data.format() != VideoTextureFormat::Nv12 {
            return Err(WgpuConverterInitError::UnsupportedTextureFormat {
                expected: VideoTextureFormat::Nv12,
                actual: data.format(),
            });
        }
        if (metadata.color_space != ColorSpace::Unspecified
            && metadata.color_space != self.params.color_space)
            || metadata.color_range != self.params.color_range
        {
            return Err(WgpuConverterInitError::IncompatibleFrame {
                expected: (self.params.color_space, self.params.color_range),
                actual: (metadata.color_space, metadata.color_range),
            });
        }

        let y_plane_view = data
            .y_plane()
            .create_view(Some("gpu-video nv12 to rgba converter y plane view"));
        let uv_plane_view = data
            .uv_plane()
            .create_view(Some("gpu-video nv12 to rgba converter uv plane view"));

        Ok(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nv12_planes_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&y_plane_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&uv_plane_view),
                },
            ],
        }))
    }

    /// Converts NV12 texture into RGBA texture.
    /// RGBA texture's usage must contain [`wgpu::TextureUsages::RENDER_ATTACHMENT`].
    pub fn convert(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        src_nv12_bind_group: &wgpu::BindGroup,
        dst_rgba_view: &wgpu::TextureView,
    ) {
        let mut render_pass = command_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_rgba_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::DontCare(unsafe { wgpu::LoadOpDontCare::enabled() }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        render_pass.set_bind_group(0, src_nv12_bind_group, &[]);
        render_pass.set_bind_group(1, &self.sampler.bg, &[]);
        render_pass.set_pipeline(&self.pipeline);
        render_pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FrameMetadata;

    fn create_noop_device() -> wgpu::Device {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::NOOP,
            backend_options: wgpu::BackendOptions {
                noop: wgpu::NoopBackendOptions {
                    enable: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("noop wgpu adapter must be available in dev-dependencies");
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_features: wgpu::Features::TEXTURE_FORMAT_NV12
                    | wgpu::Features::TEXTURE_FORMAT_16BIT_NORM,
                ..Default::default()
            }))
            .expect("noop wgpu device must support NV12 and 16BIT_NORM features");
        device
    }

    #[test]
    fn nv12_to_rgba_rejects_p010_video_texture() {
        let device = create_noop_device();
        let converter = WgpuNv12ToRgbaConverter::new(
            &device,
            WgpuConverterParameters {
                color_space: ColorSpace::BT709,
                color_range: ColorRange::Limited,
            },
        )
        .unwrap();

        let make_tex = |width, height, format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };

        let nv12_frame = OutputFrame {
            data: VideoTexture::from_nv12_texture(make_tex(352, 288, wgpu::TextureFormat::NV12)),
            metadata: FrameMetadata {
                pts: None,
                color_space: ColorSpace::BT709,
                color_range: ColorRange::Limited,
                bit_depth: 8,
            },
        };
        assert!(converter.create_input_bind_group(&nv12_frame).is_ok());

        let p010_frame = OutputFrame {
            data: VideoTexture::from_planes(
                make_tex(352, 288, wgpu::TextureFormat::R16Unorm),
                make_tex(176, 144, wgpu::TextureFormat::Rg16Unorm),
            ),
            metadata: FrameMetadata {
                pts: None,
                color_space: ColorSpace::BT709,
                color_range: ColorRange::Limited,
                bit_depth: 10,
            },
        };
        assert!(matches!(
            converter.create_input_bind_group(&p010_frame),
            Err(WgpuConverterInitError::UnsupportedTextureFormat {
                expected: VideoTextureFormat::Nv12,
                actual: VideoTextureFormat::P010,
            })
        ));
    }
}
