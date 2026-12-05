#[cfg(vulkan)]
fn main() {
    use gpu_video::{
        VideoInstance,
        parameters::{VideoDeviceDescriptor, VideoInstanceDescriptor},
    };

    let subscriber = tracing_subscriber::FmtSubscriber::builder()
        .with_max_level(tracing::Level::DEBUG)
        .finish();

    tracing::subscriber::set_global_default(subscriber).expect("Failed to initialize tracing");

    let video_instance = VideoInstance::new(&VideoInstanceDescriptor {
        enable_validations: true,
        ..Default::default()
    })
    .unwrap();

    let mut adapters: Vec<_> = video_instance.iter_adapters().unwrap().collect();
    if adapters.is_empty() {
        println!("No video-capable Vulkan adapters found.");
        return;
    }

    for (idx, adapter) in adapters.iter().enumerate() {
        let info = adapter.info();
        println!(
            "=== Adapter #{idx}: {} ({:?}) ===",
            info.name, info.device_type
        );
        println!("  Driver: {} ({})", info.driver_name, info.driver_info);
        println!("  API version: {}", info.api_version);
        println!("  Decode H.264: {:#?}", info.decode_capabilities.h264);
        println!("  Decode H.265: {:#?}", info.decode_capabilities.h265);
        println!("  Encode H.264: {:#?}", info.encode_capabilities.h264);
        println!("  Encode H.265: {:#?}", info.encode_capabilities.h265);
    }

    if let Some(video_adapter) = adapters.drain(..).next() {
        let video_device = video_adapter
            .create_device(&VideoDeviceDescriptor::default())
            .unwrap();
        std::hint::black_box(video_device);
    }
}

#[cfg(not(vulkan))]
fn main() {
    println!(
        "This crate doesn't work on your operating system, because it does not support vulkan"
    );
}
