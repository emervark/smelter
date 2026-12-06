use std::sync::Arc;

use ash::vk;

use crate::backends::vulkan::{
    codec::{DecodeCodec, ParameterSetUpdate},
    vulkan_decoder::VulkanDecoderError,
    wrappers::{ProfileInfo, VideoSession, VideoSessionParameters},
};

/// Since `VideoSessionParameters` can only add new parameter set entries (inserting an entry with
/// an existing key is prohibited), this abstraction stores owned parameter sets and recreates the
/// Vulkan session parameters object via `videoSessionParametersTemplate` when an existing key is
/// replaced.
pub(crate) struct VideoSessionParametersManager<C: DecodeCodec> {
    pub(crate) parameters: Arc<VideoSessionParameters>,
    store: C::ParameterSetStore,
    session: Arc<VideoSession>,
    update_sequence_count: u32,
    pending_rebuild: bool,
}

impl<C: DecodeCodec> VideoSessionParametersManager<C> {
    pub(crate) fn new_with_store(
        session: Arc<VideoSession>,
        store: C::ParameterSetStore,
        profile_key: &C::DecodeProfileKey,
    ) -> Result<Self, VulkanDecoderError> {
        let initial = C::all_vk_parameters(&store, profile_key);
        let parameters = Arc::new(VideoSessionParameters::new::<C>(
            session.clone(),
            initial,
            None,
            None,
        )?);

        Ok(Self {
            parameters,
            store,
            session,
            update_sequence_count: 0,
            pending_rebuild: false,
        })
    }

    pub(crate) fn store(&self) -> &C::ParameterSetStore {
        &self.store
    }

    pub(crate) fn parameters(&self) -> vk::VideoSessionParametersKHR {
        self.parameters.parameters
    }

    pub(crate) fn prepare_session_parameters(
        &self,
        session: Arc<VideoSession>,
        profile_key: &C::DecodeProfileKey,
    ) -> Result<Arc<VideoSessionParameters>, VulkanDecoderError> {
        let all_params = C::all_vk_parameters(&self.store, profile_key);
        Ok(Arc::new(VideoSessionParameters::new::<C>(
            session, all_params, None, None,
        )?))
    }

    pub(crate) fn commit_session(
        &mut self,
        session: Arc<VideoSession>,
        parameters: Arc<VideoSessionParameters>,
    ) {
        // Drop old `VideoSessionParameters` before dropping our reference to the old `VideoSession`.
        self.parameters = parameters;
        self.session = session;
        self.update_sequence_count = 0;
        self.pending_rebuild = false;
    }

    pub(crate) fn change_session(
        &mut self,
        session: Arc<VideoSession>,
        profile_key: &C::DecodeProfileKey,
    ) -> Result<(), VulkanDecoderError> {
        if self.session.session == session.session && !self.pending_rebuild {
            return Ok(());
        }

        let new_parameters = self.prepare_session_parameters(session.clone(), profile_key)?;
        self.commit_session(session, new_parameters);

        Ok(())
    }

    /// Inserts a parameter set into the owned store without updating the current Vulkan
    /// `VkVideoSessionParametersKHR` yet (used when a profile switch is pending session
    /// recreation so incompatible parameter sets are never uploaded into the old session).
    pub(crate) fn store_parameter_set_deferred(
        &mut self,
        param: C::ParameterSet,
    ) -> Result<(), VulkanDecoderError> {
        let update = C::insert_parameter_set(&mut self.store, param)?;
        if !matches!(update, ParameterSetUpdate::Unchanged) {
            self.pending_rebuild = true;
        }
        Ok(())
    }

    /// Rebuilds the current session's `VkVideoSessionParametersKHR` if any deferred updates are
    /// pending.
    pub(crate) fn flush_deferred(
        &mut self,
        profile_key: &C::DecodeProfileKey,
    ) -> Result<(), VulkanDecoderError> {
        if !self.pending_rebuild {
            return Ok(());
        }
        let session = self.session.clone();
        self.change_session(session, profile_key)
    }

    pub(crate) fn put_parameter_set(
        &mut self,
        param: C::ParameterSet,
    ) -> Result<(), VulkanDecoderError> {
        let update = C::insert_parameter_set(&mut self.store, param)?;
        match update {
            ParameterSetUpdate::Unchanged => Ok(()),
            ParameterSetUpdate::Add(vk_params) => {
                self.update_sequence_count += 1;
                self.parameters
                    .add::<C>(vk_params, self.update_sequence_count)?;
                Ok(())
            }
            ParameterSetUpdate::Replace(vk_params) => {
                let new_parameters = Arc::new(VideoSessionParameters::new::<C>(
                    self.session.clone(),
                    vk_params,
                    Some(&self.parameters),
                    None,
                )?);
                self.parameters = new_parameters;
                self.update_sequence_count = 0;
                Ok(())
            }
        }
    }
}

pub(crate) struct SessionParams<'a, C: DecodeCodec> {
    pub(crate) max_coded_extent: vk::Extent2D,
    pub(crate) max_dpb_slots: u32,
    pub(crate) max_active_references: u32,
    pub(crate) max_num_reorder_frames: u64,
    pub(crate) profile_info: Arc<ProfileInfo<'a>>,
    pub(crate) profile_key: C::DecodeProfileKey,
    pub(crate) level_idc: u8,
}

impl<C: DecodeCodec> Clone for SessionParams<'_, C> {
    fn clone(&self) -> Self {
        Self {
            max_coded_extent: self.max_coded_extent,
            max_dpb_slots: self.max_dpb_slots,
            max_active_references: self.max_active_references,
            max_num_reorder_frames: self.max_num_reorder_frames,
            profile_info: self.profile_info.clone(),
            profile_key: self.profile_key,
            level_idc: self.level_idc,
        }
    }
}

impl<'a, C: DecodeCodec> SessionParams<'a, C> {
    pub(crate) fn combine(current_params: Self, new_params: Self) -> Self {
        if !C::can_share_session(&current_params.profile_key, &new_params.profile_key) {
            return new_params;
        }

        let (profile_key, profile_info) = C::combine_profile(
            current_params.profile_key,
            current_params.profile_info,
            new_params.profile_key,
            new_params.profile_info,
        );

        Self {
            max_coded_extent: vk::Extent2D {
                width: u32::max(
                    current_params.max_coded_extent.width,
                    new_params.max_coded_extent.width,
                ),
                height: u32::max(
                    current_params.max_coded_extent.height,
                    new_params.max_coded_extent.height,
                ),
            },
            max_dpb_slots: u32::max(current_params.max_dpb_slots, new_params.max_dpb_slots),
            max_active_references: u32::max(
                current_params.max_active_references,
                new_params.max_active_references,
            ),
            // max_num_reorder_frames has to come from the new_params
            max_num_reorder_frames: new_params.max_num_reorder_frames,
            profile_info,
            profile_key,
            level_idc: u8::max(current_params.level_idc, new_params.level_idc),
        }
    }

    pub(crate) fn is_valid(&self, new_params: &Self) -> bool {
        self.max_coded_extent.width >= new_params.max_coded_extent.width
            && self.max_coded_extent.height >= new_params.max_coded_extent.height
            && self.max_dpb_slots >= new_params.max_dpb_slots
            && self.max_active_references >= new_params.max_active_references
            && C::is_profile_compatible(&self.profile_key, &new_params.profile_key)
    }
}
