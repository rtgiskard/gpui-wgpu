use super::*;
fn solid_program(fragment: &'static str) -> anyhow::Result<Arc<gpui::GpuProgram>> {
    use gpui::{GpuProgram, GpuProgramDraw, GpuProgramFormat, GpuProgramPass, GpuProgramTarget};
    GpuProgram::new(
        r#"
        @group(0) @binding(0) var<uniform> tint:vec4f;
        @vertex fn quad(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
            return vec4f(vec2f(f32(i&1u),f32(i>>1u))*2.-1.,0.,1.);
        }
        @fragment fn emit()->@location(0) vec4f{return tint;}
    "#,
        16,
        vec![GpuProgramTarget {
            divisor: 1,
            levels: 1,
            format: GpuProgramFormat::Rgba8,
        }],
        vec![GpuProgramPass {
            target: 0,
            inputs: vec![],
            draws: vec![GpuProgramDraw {
                vertex: "quad",
                fragment,
                vertices: 4,
                instances: 1,
                additive: false,
            }],
        }],
    )
}

#[test]
fn gpu_program_instances_share_code_and_isolate_invalid_entry_points() -> anyhow::Result<()> {
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let program = solid_program("emit")?;
    let mut scene = Scene::default();
    for (definition, x, color, width) in [
        (solid_program("missing")?, 0., [1f32; 4], 4),
        (program.clone(), 0., [1., 0., 0., 1.], 8),
        (program, 8., [0., 0., 1., 1.], 16),
    ] {
        let state = gpui::GpuProgramState::new(definition);
        state.publish([width, 8], bytemuck::bytes_of(&color).into())?;
        scene.insert_primitive(draw(GpuSource::Program(state), bounds(x, 0., 8., 8.)));
    }
    scene.finish();
    for _ in 0..2 {
        let image = renderer.render_scene_to_image(&scene, size(16, 8))?;
        pixel(&image, 4, 4, RED);
        pixel(&image, 12, 4, BLUE);
        assert!(
            renderer
                .core
                .resources
                .programs
                .borrow()
                .shared_compilation()
        );
    }
    assert_eq!(renderer.core.resources.programs.borrow().encodes, 2);
    Ok(())
}

#[test]
fn gpu_program_retries_paused_resize_once_after_budget_or_queue_recovers() -> anyhow::Result<()> {
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let state = gpui::GpuProgramState::new(solid_program("emit")?);
    let mut scene = Scene::default();
    scene.insert_primitive(quad(bounds(0., 0., 8., 8.), gpui::black()));
    scene.insert_primitive(draw(
        GpuSource::Program(state.clone()),
        bounds(0., 0., 8., 8.),
    ));
    scene.finish();
    let tracker = renderer.core.resources.tracker.clone();
    let programs = renderer.core.resources.programs.clone();
    let publish = |width| state.publish([width, 8], bytemuck::bytes_of(&[1f32, 0., 0., 1.]).into());
    programs.borrow_mut().set_byte_limit(800);
    tracker.hold_completion(Some(0));
    publish(8)?;
    pixel(
        &renderer.render_scene_to_image(&scene, size(8, 8))?,
        4,
        4,
        RED,
    );
    publish(16)?;
    pixel(
        &renderer.render_scene_to_image(&scene, size(8, 8))?,
        4,
        4,
        RED,
    );
    assert_eq!(
        programs.borrow().resident_bytes(),
        16 + 8 * 8 * 4 + 16 * 8 * 4
    );
    for width in [24, 20] {
        if width == 20 {
            drain_gpu_maintenance(&scene, false);
            tracker.saturate();
        }
        publish(width)?;
        pixel(
            &renderer.render_scene_to_image(&scene, size(8, 8))?,
            4,
            4,
            BLACK,
        );
        let maintain = &renderer.core.resources.gpu_maintenance;
        let waiting = maintain(false);
        assert!(waiting.pending && !waiting.redraw);
        tracker.hold_completion(None);
        tracker.complete_all();
        let ready = maintain(false);
        assert!(!ready.pending && ready.redraw);
        assert!(!maintain(false).redraw);
        pixel(
            &renderer.render_scene_to_image(&scene, size(8, 8))?,
            4,
            4,
            RED,
        );
        assert_eq!(
            programs.borrow().resident_bytes(),
            u64::from(width) * 32 + 16
        );
    }
    drain_gpu_maintenance(&scene, false);
    assert_eq!(programs.borrow().compilations, 1);
    tracker.saturate();
    publish(8)?;
    pixel(
        &renderer.render_scene_to_image(&scene, size(8, 8))?,
        4,
        4,
        BLACK,
    );
    let maintain = &renderer.core.resources.gpu_maintenance;
    assert!(!maintain(true).redraw);
    tracker.complete_all();
    assert!(!maintain(false).redraw);
    state.publish([4096, 4096], vec![0; 16].into())?;
    pixel(
        &renderer.render_scene_to_image(&scene, size(8, 8))?,
        4,
        4,
        BLACK,
    );
    let status = (renderer.core.resources.gpu_maintenance)(false);
    assert!(!status.pending && !status.redraw);
    Ok(())
}
#[test]
fn gpu_program_composes_and_replays_shared_hdr_output() -> anyhow::Result<()> {
    use gpui::{
        GpuProgram, GpuProgramDraw, GpuProgramFormat, GpuProgramInput, GpuProgramPass,
        GpuProgramState, GpuProgramTarget,
    };
    let shader = r#"
        @group(0) @binding(0) var<uniform> tint: vec4f;
        @group(0) @binding(1) var source: texture_2d<f32>;
        @group(0) @binding(2) var linear_sampler: sampler;
        @vertex fn quad(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
            return vec4f(vec2f(f32(i&1u),f32(i>>1u))*2.-1.,0.,1.);
        }
        @fragment fn emit() -> @location(0) vec4f {return tint;}
        @fragment fn combine() -> @location(0) vec4f {
            return textureSample(source,linear_sampler,vec2f(.5))*vec4f(.5,.5,.5,1.);
        }"#;
    let pass = |target, fragment, inputs| GpuProgramPass {
        target,
        inputs,
        draws: vec![GpuProgramDraw {
            vertex: "quad",
            fragment,
            vertices: 4,
            instances: if target == 0 { 2 } else { 1 },
            additive: target == 0,
        }],
    };
    let hdr = GpuProgramTarget {
        divisor: 2,
        levels: 1,
        format: GpuProgramFormat::Rgba16Float,
    };
    let output = GpuProgramTarget {
        divisor: 1,
        levels: 1,
        format: GpuProgramFormat::Rgba8,
    };
    let read = GpuProgramInput {
        target: 0,
        level: None,
    };
    assert!(
        GpuProgram::new(
            shader,
            16,
            vec![output],
            vec![pass(0, "combine", vec![read])]
        )
        .is_err()
    );
    let chain = GpuProgramTarget { levels: 2, ..hdr };
    let previous = GpuProgramInput {
        target: 0,
        level: Some(0),
    };
    let build_chain = |input| {
        GpuProgram::new(
            shader,
            16,
            vec![chain, output],
            vec![
                pass(0, "emit", vec![]),
                pass(0, "combine", vec![input]),
                pass(
                    1,
                    "combine",
                    vec![GpuProgramInput {
                        target: 0,
                        level: Some(1),
                    }],
                ),
            ],
        )
    };
    assert!(build_chain(read).is_err());
    let mip = GpuProgramState::new(build_chain(previous)?);
    mip.publish([8, 8], bytemuck::bytes_of(&[1f32, 0., 0., 1.]).into())?;
    let mut mip_renderer = WgpuHeadlessRenderer::new()?;
    pixel(
        &mip_renderer.render_scene_to_image(&program_scene(&[mip]), size(8, 8))?,
        4,
        4,
        RED,
    );
    let definition = GpuProgram::new(
        shader,
        16,
        vec![hdr, output],
        vec![pass(0, "emit", vec![]), pass(1, "combine", vec![read])],
    )?;
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let mut scene = Scene::default();
    scene.insert_primitive(quad(bounds(0., 0., 24., 8.), gpui::black()));
    // Empty publications must not displace the valid program that follows.
    let program = GpuProgramState::new(definition.clone());
    for _ in 0..16 {
        let empty = GpuProgramState::new(definition.clone());
        scene.insert_primitive(draw(GpuSource::Program(empty), bounds(0., 0., 24., 8.)));
    }
    for x in [0., 12.] {
        let mut placement = draw(GpuSource::Program(program.clone()), bounds(x, 0., 12., 8.));
        placement.content_mask.bounds = bounds(x + 2., 0., 10., 8.);
        placement.opacity = if x == 0. { 1. } else { 0.5 };
        scene.insert_primitive(placement);
    }
    scene.insert_primitive(draw(
        GpuSource::Fixed(frame([0., 0., 1., 1.])),
        bounds(6., 0., 3., 8.),
    ));
    scene.finish();
    let publish = |size, color: [f32; 4]| program.publish(size, bytemuck::bytes_of(&color).into());
    publish([12, 8], [1., 0., 0., 1.])?;
    assert!(program.publish([0, 0], vec![0; 16].into()).is_err());
    for _ in 0..2 {
        let image = renderer.render_scene_to_image(&scene, size(24, 8))?;
        pixel(&image, 0, 4, BLACK);
        pixel(&image, 3, 4, RED);
        pixel(&image, 7, 4, BLUE);
        pixel(&image, 16, 4, [128, 0, 0, 255]);
    }
    assert_eq!(renderer.core.resources.programs.borrow().encodes, 1);
    publish([24, 16], [0., 0., 1., 1.])?;
    pixel(
        &renderer.render_scene_to_image(&scene, size(24, 8))?,
        3,
        4,
        BLUE,
    );
    assert_eq!(renderer.core.resources.programs.borrow().encodes, 2);
    drain_gpu_maintenance(&scene, true);
    assert_eq!(
        renderer.core.resources.programs.borrow().resident_bytes(),
        0
    );
    pixel(
        &renderer.render_scene_to_image(&scene, size(24, 8))?,
        3,
        4,
        BLUE,
    );
    assert_eq!(renderer.core.resources.programs.borrow().encodes, 3);
    program.clear();
    pixel(
        &renderer.render_scene_to_image(&scene, size(24, 8))?,
        3,
        4,
        BLACK,
    );
    Ok(())
}

fn program_scene(states: &[Arc<gpui::GpuProgramState>]) -> Scene {
    let mut scene = Scene::default();
    scene.insert_primitive(quad(bounds(0., 0., 8., 8.), gpui::black()));
    for state in states {
        scene.insert_primitive(draw(
            GpuSource::Program(state.clone()),
            bounds(0., 0., 8., 8.),
        ));
    }
    scene.finish();
    scene
}

#[test]
fn gpu_program_queue_pressure_recovers_ordinary_material() -> anyhow::Result<()> {
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let tracker = renderer.core.resources.tracker.clone();
    tracker.hold_completion(Some(0));
    let state = gpui::GpuProgramState::new(solid_program("emit")?);
    state.publish([8, 8], bytemuck::bytes_of(&[1f32, 0., 0., 1.]).into())?;
    let scene = program_scene(&[state]);
    for _ in 0..crate::submission::MAX_PENDING_SUBMISSIONS {
        pixel(
            &renderer.render_scene_to_image(&scene, size(8, 8))?,
            4,
            4,
            RED,
        );
    }
    let mut ordinary = Scene::default();
    ordinary.insert_primitive(quad(bounds(0., 0., 8., 8.), gpui::black()));
    ordinary.insert_primitive(draw(
        GpuSource::Fixed(frame([0., 0., 1., 1.])),
        bounds(0., 0., 8., 8.),
    ));
    ordinary.finish();
    pixel(
        &renderer.render_scene_to_image(&ordinary, size(8, 8))?,
        4,
        4,
        BLACK,
    );
    tracker.hold_completion(None);
    let maintain = renderer.core.resources.gpu_maintenance.clone();
    assert!(maintain(false).redraw);
    assert!(!maintain(false).redraw);
    pixel(
        &renderer.render_scene_to_image(&ordinary, size(8, 8))?,
        4,
        4,
        BLUE,
    );
    Ok(())
}

#[test]
fn gpu_program_competing_instances_converge_in_scene_order() -> anyhow::Result<()> {
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let tracker = renderer.core.resources.tracker.clone();
    let programs = renderer.core.resources.programs.clone();
    programs.borrow_mut().set_byte_limit(300);
    let definition = solid_program("emit")?;
    let a = gpui::GpuProgramState::new(definition.clone());
    let b = gpui::GpuProgramState::new(definition);
    a.publish([8, 8], bytemuck::bytes_of(&[1f32, 0., 0., 1.]).into())?;
    b.publish([8, 8], bytemuck::bytes_of(&[0f32, 0., 1., 1.]).into())?;
    tracker.hold_completion(Some(0));
    pixel(
        &renderer.render_scene_to_image(&program_scene(std::slice::from_ref(&b)), size(8, 8))?,
        4,
        4,
        BLUE,
    );
    let scene = program_scene(&[a, b]);
    pixel(
        &renderer.render_scene_to_image(&scene, size(8, 8))?,
        4,
        4,
        BLACK,
    );
    assert_eq!(tracker.submitted(), 1);
    tracker.hold_completion(None);
    let maintain = renderer.core.resources.gpu_maintenance.clone();
    assert!(maintain(false).redraw);
    pixel(
        &renderer.render_scene_to_image(&scene, size(8, 8))?,
        4,
        4,
        RED,
    );
    assert!(!maintain(false).redraw);
    Ok(())
}

#[test]
fn gpu_program_discarded_encoder_does_not_publish_pixels() -> anyhow::Result<()> {
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let state = gpui::GpuProgramState::new(solid_program("emit")?);
    state.publish([8, 8], bytemuck::bytes_of(&[1f32, 0., 0., 1.]).into())?;
    let scene = program_scene(&[state]);
    let resources = &renderer.core.resources;
    let mut encoder = resources.device.create_command_encoder(&Default::default());
    resources.tracker.begin_frame(&resources.device);
    resources.programs.borrow_mut().prepare(
        crate::gpu_program::EncodeContext {
            device: &resources.device,
            queue: &resources.queue,
            encoder: &mut encoder,
        },
        renderer.core.target_format,
        &scene.gpu_draws,
        size(8, 8),
        &resources.tracker,
    );
    drop(encoder);
    resources.queue.submit(std::iter::empty());
    resources.tracker.submit(&resources.queue);
    pixel(
        &renderer.render_scene_to_image(&scene, size(8, 8))?,
        4,
        4,
        RED,
    );
    assert_eq!(renderer.core.resources.programs.borrow().encodes, 2);
    Ok(())
}
