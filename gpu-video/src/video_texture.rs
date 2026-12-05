/// Pixel layout of a [`VideoTexture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VideoTextureFormat {
    /// 8-bit 4:2:0 semi-planar YUV (Y: [`wgpu::TextureFormat::R8Unorm`],
    /// UV: [`wgpu::TextureFormat::Rg8Unorm`], stored either as a single
    /// [`wgpu::TextureFormat::NV12`] texture or as two separate plane textures).
    Nv12,
    /// 10-bit 4:2:0 semi-planar YUV in P010 layout (two separate plane textures:
    /// Y: [`wgpu::TextureFormat::R16Unorm`], UV: [`wgpu::TextureFormat::Rg16Unorm`],
    /// with 10-bit samples in the upper bits).
    P010,
}

/// A semi-planar 4:2:0 video frame stored in wgpu textures: either one
/// [`wgpu::TextureFormat::NV12`] texture or one texture per plane (NV12 `R8Unorm`/`Rg8Unorm` or
/// P010 `R16Unorm`/`Rg16Unorm`). [`VideoTexture::y_plane`] and [`VideoTexture::uv_plane`] work the
/// same way for all representations; use [`VideoTexture::format`] to distinguish NV12 from P010.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VideoTexture(Planes);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Planes {
    #[cfg_attr(video_toolbox, expect(dead_code))]
    Single(wgpu::Texture),
    Separated {
        y: wgpu::Texture,
        uv: wgpu::Texture,
    },
}

impl VideoTexture {
    #[cfg_attr(video_toolbox, expect(dead_code))]
    pub(crate) fn from_nv12_texture(texture: wgpu::Texture) -> Self {
        Self(Planes::Single(texture))
    }

    pub(crate) fn from_planes(y_texture: wgpu::Texture, uv_texture: wgpu::Texture) -> Self {
        Self(Planes::Separated {
            y: y_texture,
            uv: uv_texture,
        })
    }

    /// Pixel layout of the frame (8-bit [`VideoTextureFormat::Nv12`] or 10-bit
    /// [`VideoTextureFormat::P010`]).
    pub fn format(&self) -> VideoTextureFormat {
        match &self.0 {
            Planes::Single(_) => VideoTextureFormat::Nv12,
            Planes::Separated { y, .. } => match y.format() {
                wgpu::TextureFormat::R16Unorm => VideoTextureFormat::P010,
                _ => VideoTextureFormat::Nv12,
            },
        }
    }

    /// The whole frame as one NV12 texture, if it is stored that way.
    pub fn nv12_texture(&self) -> Option<&wgpu::Texture> {
        match &self.0 {
            Planes::Single(texture) => Some(texture),
            Planes::Separated { .. } => None,
        }
    }

    /// Size of the frame in luma samples.
    pub fn size(&self) -> wgpu::Extent3d {
        match &self.0 {
            Planes::Single(texture) => texture.size(),
            Planes::Separated { y, .. } => y.size(),
        }
    }

    pub fn width(&self) -> u32 {
        self.size().width
    }

    pub fn height(&self) -> u32 {
        self.size().height
    }

    pub fn usage(&self) -> wgpu::TextureUsages {
        match &self.0 {
            Planes::Single(texture) => texture.usage(),
            Planes::Separated { y, .. } => y.usage(),
        }
    }

    pub fn y_plane(&self) -> VideoTexturePlane<'_> {
        match &self.0 {
            Planes::Single(texture) => VideoTexturePlane {
                texture,
                aspect: wgpu::TextureAspect::Plane0,
                format: wgpu::TextureFormat::R8Unorm,
                size: texture.size(),
            },
            Planes::Separated { y, .. } => VideoTexturePlane {
                texture: y,
                aspect: wgpu::TextureAspect::All,
                format: y.format(),
                size: y.size(),
            },
        }
    }

    pub fn uv_plane(&self) -> VideoTexturePlane<'_> {
        match &self.0 {
            Planes::Single(texture) => {
                let size = texture.size();
                VideoTexturePlane {
                    texture,
                    aspect: wgpu::TextureAspect::Plane1,
                    format: wgpu::TextureFormat::Rg8Unorm,
                    size: wgpu::Extent3d {
                        width: size.width / 2,
                        height: size.height / 2,
                        depth_or_array_layers: size.depth_or_array_layers,
                    },
                }
            }
            Planes::Separated { uv, .. } => VideoTexturePlane {
                texture: uv,
                aspect: wgpu::TextureAspect::All,
                format: uv.format(),
                size: uv.size(),
            },
        }
    }

    pub fn planes(&self) -> [VideoTexturePlane<'_>; 2] {
        [self.y_plane(), self.uv_plane()]
    }

    /// Records a copy of both planes into `destination`, which needs the same size.
    /// wgpu cannot copy from separate plane textures into an NV12 texture.
    pub fn copy_to(&self, command_encoder: &mut wgpu::CommandEncoder, destination: &VideoTexture) {
        // NV12 wgpu textures can't be copied per plane
        if let Planes::Single(source) = &self.0
            && let Planes::Single(destination) = &destination.0
        {
            command_encoder.copy_texture_to_texture(
                source.as_image_copy(),
                destination.as_image_copy(),
                source.size(),
            );
            return;
        }

        for (source_plane, destination_plane) in self.planes().into_iter().zip(destination.planes())
        {
            command_encoder.copy_texture_to_texture(
                source_plane.as_image_copy(),
                destination_plane.as_image_copy(),
                source_plane.size(),
            );
        }
    }
}

/// One plane of a [`VideoTexture`]: the texture, the aspect selecting the plane in it, and the
/// plane's format and size.
#[derive(Debug, Clone, Copy)]
pub struct VideoTexturePlane<'a> {
    texture: &'a wgpu::Texture,
    aspect: wgpu::TextureAspect,
    format: wgpu::TextureFormat,
    size: wgpu::Extent3d,
}

impl<'a> VideoTexturePlane<'a> {
    /// The texture holding this plane. Use it together with [`VideoTexturePlane::aspect`].
    pub fn texture(&self) -> &'a wgpu::Texture {
        self.texture
    }

    pub fn aspect(&self) -> wgpu::TextureAspect {
        self.aspect
    }

    /// [`wgpu::TextureFormat::R8Unorm`] / [`wgpu::TextureFormat::Rg8Unorm`] for NV12, or
    /// [`wgpu::TextureFormat::R16Unorm`] / [`wgpu::TextureFormat::Rg16Unorm`] for P010.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Size in the plane's own texels, so UV is half the frame size.
    pub fn size(&self) -> wgpu::Extent3d {
        self.size
    }

    pub fn create_view(&self, label: Option<&str>) -> wgpu::TextureView {
        self.create_view_with_usage(label, None)
    }

    pub fn create_view_with_usage(
        &self,
        label: Option<&str>,
        usage: Option<wgpu::TextureUsages>,
    ) -> wgpu::TextureView {
        self.texture.create_view(&wgpu::TextureViewDescriptor {
            label,
            format: Some(self.format),
            dimension: Some(wgpu::TextureViewDimension::D2),
            usage,
            aspect: self.aspect,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
        })
    }

    /// Like [`wgpu::Texture::as_image_copy`], with the plane's aspect.
    pub fn as_image_copy(&self) -> wgpu::TexelCopyTextureInfo<'a> {
        wgpu::TexelCopyTextureInfo {
            texture: self.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: self.aspect,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn video_texture_format_distinguishes_nv12_and_p010() {
        let device = create_noop_device();
        let usage = wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;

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
                usage,
                view_formats: &[],
            })
        };

        // Single NV12 texture -> VideoTextureFormat::Nv12.
        let nv12_single =
            VideoTexture::from_nv12_texture(make_tex(352, 288, wgpu::TextureFormat::NV12));
        assert_eq!(nv12_single.format(), VideoTextureFormat::Nv12);
        assert!(nv12_single.nv12_texture().is_some());
        assert_eq!(nv12_single.y_plane().format(), wgpu::TextureFormat::R8Unorm);
        assert_eq!(nv12_single.y_plane().aspect(), wgpu::TextureAspect::Plane0);
        assert_eq!(
            nv12_single.uv_plane().format(),
            wgpu::TextureFormat::Rg8Unorm
        );
        assert_eq!(nv12_single.uv_plane().aspect(), wgpu::TextureAspect::Plane1);

        // Two-plane 8-bit NV12 -> VideoTextureFormat::Nv12.
        let nv12_planes = VideoTexture::from_planes(
            make_tex(352, 288, wgpu::TextureFormat::R8Unorm),
            make_tex(176, 144, wgpu::TextureFormat::Rg8Unorm),
        );
        assert_eq!(nv12_planes.format(), VideoTextureFormat::Nv12);
        assert!(nv12_planes.nv12_texture().is_none());
        assert_eq!(nv12_planes.y_plane().format(), wgpu::TextureFormat::R8Unorm);
        assert_eq!(
            nv12_planes.uv_plane().format(),
            wgpu::TextureFormat::Rg8Unorm
        );

        // Two-plane 10-bit P010 -> VideoTextureFormat::P010.
        let p010 = VideoTexture::from_planes(
            make_tex(352, 288, wgpu::TextureFormat::R16Unorm),
            make_tex(176, 144, wgpu::TextureFormat::Rg16Unorm),
        );
        assert_eq!(p010.format(), VideoTextureFormat::P010);
        assert!(p010.nv12_texture().is_none());
        assert_eq!(p010.width(), 352);
        assert_eq!(p010.height(), 288);
        assert_eq!(p010.y_plane().format(), wgpu::TextureFormat::R16Unorm);
        assert_eq!(p010.y_plane().aspect(), wgpu::TextureAspect::All);
        assert_eq!(
            p010.y_plane().size(),
            wgpu::Extent3d {
                width: 352,
                height: 288,
                depth_or_array_layers: 1,
            }
        );
        assert_eq!(p010.uv_plane().format(), wgpu::TextureFormat::Rg16Unorm);
        assert_eq!(p010.uv_plane().aspect(), wgpu::TextureAspect::All);
        assert_eq!(
            p010.uv_plane().size(),
            wgpu::Extent3d {
                width: 176,
                height: 144,
                depth_or_array_layers: 1,
            }
        );
    }
}
