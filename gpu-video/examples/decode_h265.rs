#[cfg(supported)]
fn main() {
    use std::io::{BufWriter, Write};

    use gpu_video::{
        EncodedInputChunk, OutputFrame, RawFrameData, VideoInstance,
        parameters::{DecoderParametersH265, VideoDeviceDescriptor, VideoInstanceDescriptor},
    };

    let subscriber = tracing_subscriber::FmtSubscriber::builder()
        .with_max_level(tracing::Level::INFO)
        .finish();

    tracing::subscriber::set_global_default(subscriber).expect("Failed to initialize tracing");

    let args = std::env::args().collect::<Vec<_>>();
    if args.len() != 3 {
        eprintln!("usage: {} INPUT.hevc OUTPUT.nv12", args[0]);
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
    let video_adapter = video_instance
        .iter_adapters()
        .unwrap()
        .find(|adapter| {
            adapter
                .info()
                .decode_capabilities
                .h265
                .is_some_and(|caps| caps.main_profile.is_some())
        })
        .expect("No adapter supporting H.265 Main decoding found");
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
        for frame in frame_receiver.iter() {
            last_dimensions = (frame.data.width, frame.data.height);
            writer.write_all(&frame.data.frame).unwrap();
            frame_count += 1;
        }
        writer.flush().unwrap();
        tracing::info!(
            "Wrote {frame_count} NV12 frame(s) ({}x{}) to {output_path}",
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
