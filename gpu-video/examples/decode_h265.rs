#[cfg(supported)]
fn main() {
    use std::io::{BufWriter, Write};

    use gpu_video::{
        EncodedInputChunk, OutputFrame, PixelFormat, RawFrameData, VideoInstance,
        parameters::{DecoderParametersH265, VideoDeviceDescriptor, VideoInstanceDescriptor},
    };

    let subscriber = tracing_subscriber::FmtSubscriber::builder()
        .with_max_level(tracing::Level::INFO)
        .finish();

    tracing::subscriber::set_global_default(subscriber).expect("Failed to initialize tracing");

    let args = std::env::args().collect::<Vec<_>>();
    if args.len() != 3 {
        eprintln!("usage: {} INPUT.hevc OUTPUT.raw", args[0]);
        std::process::exit(1);
    }

    let input_path = &args[1];
    let output_path = args[2].clone();
    let hevc_bytestream = std::fs::read(input_path).unwrap_or_else(|e| {
        panic!("Failed to read {input_path}: {e}");
    });

    let video_instance = VideoInstance::new(&VideoInstanceDescriptor {
        enable_validations: true,
        ..Default::default()
    })
    .unwrap();
    let mut h265_adapters: Vec<_> =
        video_instance
            .iter_adapters()
            .unwrap()
            .filter(|adapter| {
                adapter.info().decode_capabilities.h265.is_some_and(|caps| {
                    caps.main_profile.is_some() || caps.main10_profile.is_some()
                })
            })
            .collect();
    // Prefer an adapter supporting both Main and Main10 when multiple GPUs are present.
    h265_adapters.sort_by_key(|adapter| {
        let caps = adapter.info().decode_capabilities.h265.unwrap();
        !(caps.main_profile.is_some() && caps.main10_profile.is_some())
    });
    let video_adapter = h265_adapters
        .into_iter()
        .next()
        .expect("No adapter supporting H.265 decoding found");
    let video_device = video_adapter
        .create_device(&VideoDeviceDescriptor::default())
        .unwrap();

    let (frame_sender, frame_receiver) = std::sync::mpsc::channel::<OutputFrame<RawFrameData>>();

    let writer_thread_handle = std::thread::spawn(move || {
        let output_file = std::fs::File::create(&output_path).unwrap_or_else(|e| {
            panic!("Failed to create {output_path}: {e}");
        });
        let mut writer = BufWriter::new(output_file);
        let mut frame_count = 0usize;
        let mut last_dimensions = (0u32, 0u32);
        let mut last_format = None;
        for frame in frame_receiver.iter() {
            last_dimensions = (frame.data.width, frame.data.height);
            last_format = Some(frame.data.format);
            writer.write_all(&frame.data.frame).unwrap();
            frame_count += 1;
        }
        writer.flush().unwrap();
        let format_label = match last_format {
            Some(PixelFormat::Nv12) => "NV12",
            Some(PixelFormat::P010) => "P010LE",
            None => "raw",
        };
        tracing::info!(
            "Wrote {frame_count} {format_label} frame(s) ({}x{}) to {output_path}",
            last_dimensions.0,
            last_dimensions.1
        );
    });

    let on_frame = move |output_frame| {
        frame_sender.send(output_frame).unwrap();
    };

    let mut decoder = video_device
        .create_bytes_decoder_h265(DecoderParametersH265::default(), on_frame)
        .unwrap();

    for chunk in hevc_bytestream.chunks(256) {
        let data = EncodedInputChunk {
            data: chunk,
            pts: None,
        };

        decoder.decode(data).unwrap();
    }

    decoder.flush().unwrap();
    drop(decoder);

    writer_thread_handle.join().unwrap();
}

#[cfg(not(supported))]
fn main() {
    println!(
        "This crate doesn't work on your operating system, because it does not support vulkan or video toolbox"
    );
}
