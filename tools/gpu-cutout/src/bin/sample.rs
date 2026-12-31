//! Render paired RGBA8 and BC7 cutoff decisions to an integer attachment.
use wgpu::{util::DeviceExt, *};
const CASES: [&str; 8] = [
    "centers", "fixed", "half", "rotated", "quarter", "clamped", "oblique", "aniso4",
];

fn main() {
    let dir =
        std::path::PathBuf::from(std::env::args_os().nth(1).expect("Usage: sample DIRECTORY"));
    let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
        power_preference: PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .unwrap();
    let info = adapter.get_info();
    println!(
        "adapter,{:?},{:?},{:?}",
        info.name, info.backend, info.device_type
    );
    assert_ne!(info.device_type, DeviceType::Cpu);
    let (dev, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
        required_features: Features::TEXTURE_COMPRESSION_BC,
        ..Default::default()
    }))
    .unwrap();
    let module = dev.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(include_str!("../cutout.wgsl").into()),
    });
    let pipeline = dev.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(TextureFormat::R8Uint.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let sampler = |address, anisotropy_clamp| {
        dev.create_sampler(&SamplerDescriptor {
            address_mode_u: address,
            address_mode_v: address,
            anisotropy_clamp,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        })
    };
    let samplers = [
        sampler(AddressMode::Repeat, 1),
        sampler(AddressMode::ClampToEdge, 1),
        sampler(AddressMode::Repeat, 4),
    ];
    let size = |n| Extent3d {
        width: n,
        height: n,
        depth_or_array_layers: 1,
    };
    let desc = |n, mip_level_count, format, usage| TextureDescriptor {
        label: None,
        size: size(n),
        mip_level_count,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    };
    let mut names = std::fs::read_dir(&dir)
        .unwrap()
        .map(|f| f.unwrap().path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "rgba"))
        .collect::<Vec<_>>();
    names.sort();
    assert!(!names.is_empty());
    for path in names {
        let name = path.file_stem().unwrap().to_str().unwrap();
        for threshold in [96u32, 128, 160] {
            let images = ["rgba", "quality", "grid", "contour"].map(|suffix| {
                let data = if suffix == "rgba" {
                    std::fs::read(&path)
                } else {
                    std::fs::read(dir.join(format!("{name}.{threshold}.{suffix}.bc7")))
                }
                .unwrap();
                let format = if suffix == "rgba" {
                    assert_eq!(data.len(), 1398100);
                    TextureFormat::Rgba8UnormSrgb
                } else {
                    assert_eq!(data.len(), 349552);
                    TextureFormat::Bc7RgbaUnormSrgb
                };
                dev.create_texture_with_data(
                    &queue,
                    &desc(512, 10, format, TextureUsages::TEXTURE_BINDING),
                    util::TextureDataOrder::LayerMajor,
                    &data,
                )
                .create_view(&Default::default())
            });
            for (mode, case) in CASES.iter().enumerate() {
                let sampler = &samplers[match mode {
                    5 => 1,
                    7 => 2,
                    _ => 0,
                }];
                let mut entries = images
                    .iter()
                    .enumerate()
                    .map(|(i, image)| BindGroupEntry {
                        binding: i as u32,
                        resource: BindingResource::TextureView(image),
                    })
                    .collect::<Vec<_>>();
                entries.push(BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Sampler(sampler),
                });
                let group = dev.create_bind_group(&BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
                for level in 0..10u32 {
                    let step = threshold * 256 + mode as u32 * 16 + level;
                    let side = match mode {
                        0 => 512,
                        1 | 2 => 2048,
                        _ => 1024,
                    } >> level;
                    let stride = side.max(256u32);
                    let target = dev.create_texture(&desc(
                        side,
                        1,
                        TextureFormat::R8Uint,
                        TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                    ));
                    let view = target.create_view(&Default::default());
                    let staging = dev.create_buffer(&BufferDescriptor {
                        label: None,
                        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                        size: u64::from(stride * side),
                        mapped_at_creation: false,
                    });
                    let mut enc = dev.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
                            color_attachments: &[Some(RenderPassColorAttachment {
                                view: &view,
                                resolve_target: None,
                                depth_slice: None,
                                ops: Operations {
                                    load: LoadOp::Clear(Color::BLACK),
                                    store: StoreOp::Store,
                                },
                            })],
                            ..Default::default()
                        });
                        pass.set_pipeline(&pipeline);
                        pass.set_bind_group(0, &group, &[]);
                        pass.draw(0..3, step..step + 1);
                    }
                    enc.copy_texture_to_buffer(
                        target.as_image_copy(),
                        TexelCopyBufferInfo {
                            buffer: &staging,
                            layout: TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(stride),
                                rows_per_image: None,
                            },
                        },
                        size(side),
                    );
                    queue.submit([enc.finish()]);
                    let (tx, rx) = std::sync::mpsc::sync_channel(1);
                    staging
                        .slice(..)
                        .map_async(MapMode::Read, move |r| tx.send(r).unwrap());
                    dev.poll(PollType::wait_indefinitely()).unwrap();
                    rx.recv().unwrap().unwrap();
                    let buf = staging.slice(..).get_mapped_range().unwrap();
                    let mut hist = [0u32; 16];
                    for row in buf.chunks_exact(stride as usize) {
                        for &v in &row[..side as usize] {
                            hist[v as usize] += 1;
                        }
                    }
                    let count = |mask: usize| -> u32 {
                        hist.iter()
                            .enumerate()
                            .filter(|(i, _)| (i & mask).count_ones() == 1)
                            .map(|(_, n)| n)
                            .sum()
                    };
                    assert_eq!(hist.iter().sum::<u32>(), side * side);
                    for (mask, policy) in [(2, "quality"), (4, "grid"), (8, "contour")] {
                        let (mut fixed, mut introduced) = (0, 0);
                        for (i, &n) in hist.iter().enumerate() {
                            let truth = i & 1 != 0;
                            let old = (i & 2 != 0) != truth;
                            let new = (i & mask != 0) != truth;
                            if old && !new {
                                fixed += n
                            }
                            if !old && new {
                                introduced += n
                            }
                        }
                        let errors = count(1 | mask);
                        assert_eq!(errors + fixed, count(3) + introduced);
                        if mode == 0 {
                            assert_eq!(
                                errors, 0,
                                "{name} level {level} threshold {threshold} {policy}"
                            )
                        }
                        println!("gpu,{name},{threshold},{case},{level},{policy},{},{},{},{errors},{fixed},{introduced}",side*side,count(1),count(mask));
                    }
                }
            }
        }
    }
}
