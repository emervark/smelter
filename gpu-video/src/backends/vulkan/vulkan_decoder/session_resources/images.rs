use std::sync::{Arc, Mutex};

use ash::vk;

use crate::backends::vulkan::{
    codec::DecodeCodec,
    vulkan_decoder::VulkanDecoderError,
    vulkan_device::DecodingDevice,
    wrappers::{
        CodingImageBundle, DecodedPicturesBuffer, Image, ImageLayoutTracker, ImageWithView,
        OpenCommandBuffer, ProfileInfo,
    },
};

pub(crate) struct DecodingImages<'a> {
    pub(crate) dpb: DecodedPicturesBuffer<'a>,
    pub(crate) dst_image: Option<CodingImageBundle<'a>>,
}

impl<'a> DecodingImages<'a> {
    pub(crate) fn target_picture_resource_info(
        &'a self,
        new_reference_slot_index: usize,
    ) -> Option<vk::VideoPictureResourceInfoKHR<'a>> {
        match &self.dst_image {
            Some(image) => Some(image.video_resource_info[0]),
            None => self.video_resource_info(new_reference_slot_index).copied(),
        }
    }

    pub(crate) fn target_info(&self, new_reference_slot_index: usize) -> (Arc<Image>, usize) {
        match &self.dst_image {
            Some(image) => (image.image_with_view.target_info(0), 0),
            None => (
                self.dpb
                    .image
                    .image_with_view
                    .target_info(new_reference_slot_index),
                new_reference_slot_index,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new<C: DecodeCodec>(
        decoding_device: &DecodingDevice<C>,
        command_buffer: &mut OpenCommandBuffer,
        image_tracker: Arc<Mutex<ImageLayoutTracker>>,
        profile: &ProfileInfo,
        video_caps: &vk::VideoCapabilitiesKHR<'_>,
        dpb_format: &vk::VideoFormatPropertiesKHR<'a>,
        dst_format: &Option<vk::VideoFormatPropertiesKHR<'a>>,
        max_coded_extent: vk::Extent2D,
        max_dpb_slots: u32,
        additional_queue_index: u32,
    ) -> Result<Self, VulkanDecoderError> {
        let dpb_image_usage = if dst_format.is_some() {
            dpb_format.image_usage_flags & vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
        } else {
            dpb_format.image_usage_flags
                & (vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
                    | vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::STORAGE)
        };

        let queue_indices = [
            additional_queue_index,
            decoding_device.decode_queues.family_index as u32,
        ];

        let granularity = video_caps.picture_access_granularity;
        let image_extent = align_image_extent(max_coded_extent, granularity)?;

        let dpb = DecodedPicturesBuffer::new(
            decoding_device,
            command_buffer,
            image_tracker.clone(),
            false,
            &profile.profile_info,
            dpb_image_usage,
            dpb_format,
            image_extent,
            max_dpb_slots,
            if dst_format.is_some() {
                None
            } else {
                Some(&queue_indices)
            },
            vk::ImageLayout::VIDEO_DECODE_DPB_KHR,
        )?;

        let dst_image = dst_format
            .map(|dst_format| {
                let dst_image_usage = dst_format.image_usage_flags
                    & (vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::STORAGE);
                CodingImageBundle::new(
                    decoding_device,
                    command_buffer,
                    image_tracker,
                    &dst_format,
                    image_extent,
                    dst_image_usage,
                    false,
                    &profile.profile_info,
                    1,
                    Some(&queue_indices),
                    vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                )
            })
            .transpose()?;

        let mut images = Self { dpb, dst_image };
        images.update_coded_extent(max_coded_extent)?;

        Ok(images)
    }

    #[allow(dead_code)]
    pub(crate) fn dbp_extent(&self) -> vk::Extent3D {
        self.dpb.image.extent()
    }

    #[allow(dead_code)]
    pub(crate) fn dst_extent(&self) -> Option<vk::Extent3D> {
        self.dst_image.as_ref().map(|i| i.extent())
    }

    pub(crate) fn reference_slot_info(&self) -> Vec<vk::VideoReferenceSlotInfoKHR<'_>> {
        self.dpb.reference_slot_info()
    }

    pub(crate) fn next_free_slot(&self) -> Result<usize, VulkanDecoderError> {
        Ok(self.dpb.next_free_slot()?)
    }

    pub(crate) fn mark_slot_active(&mut self, i: usize) {
        self.dpb.mark_slot_active(i);
    }

    pub(crate) fn video_resource_info(
        &self,
        i: usize,
    ) -> Option<&vk::VideoPictureResourceInfoKHR<'_>> {
        self.dpb.video_resource_info(i)
    }

    pub(crate) fn update_coded_extent(
        &mut self,
        coded_extent: vk::Extent2D,
    ) -> Result<(), VulkanDecoderError> {
        self.dpb.update_coded_extent(coded_extent)?;
        if let Some(dst) = &mut self.dst_image {
            dst.update_coded_extent(coded_extent)?;
        }

        Ok(())
    }

    pub(crate) fn free_reference_picture(&mut self, i: usize) {
        self.dpb.free_reference_picture(i);
    }

    pub(crate) fn reset_all_allocations(&mut self) {
        self.dpb.reset_all_allocations();
    }

    pub(crate) fn dpb_image_with_view(&self) -> Arc<ImageWithView> {
        self.dpb.image.image_with_view.clone()
    }

    pub(crate) fn dst_image_with_view(&self) -> Option<Arc<ImageWithView>> {
        self.dst_image.as_ref().map(|i| i.image_with_view.clone())
    }
}

fn align_up(value: u32, alignment: u32) -> Result<u32, VulkanDecoderError> {
    let align = alignment.max(1);
    let rem = value % align;
    let add = if rem == 0 { 0 } else { align - rem };
    value.checked_add(add).ok_or_else(|| {
        VulkanDecoderError::InvalidInputData(format!(
            "coded extent dimension {value} overflows when aligned to granularity {align}"
        ))
    })
}

pub(super) fn align_image_extent(
    coded_extent: vk::Extent2D,
    picture_access_granularity: vk::Extent2D,
) -> Result<vk::Extent2D, VulkanDecoderError> {
    Ok(vk::Extent2D {
        width: align_up(coded_extent.width, picture_access_granularity.width)?,
        height: align_up(coded_extent.height, picture_access_granularity.height)?,
    })
}
