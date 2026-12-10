use serde::{Deserialize, Serialize};

/// Graphics quality presets. Each preset maps to a concrete `RenderSettings`
/// configuration that the renderer applies to every render path (main surface,
/// editor viewport, asset preview).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum QualityPreset {
    /// Prioritise performance: reduced render scale, no shadows, no post-FX,
    /// fast shader, no MSAA.
    Low,
    /// Balanced quality/performance: full render scale, low shadows, standard
    /// shader, 2x MSAA.
    #[default]
    Medium,
    /// High image quality: full render scale, high shadows, quality shader,
    /// 4x MSAA.
    High,
    /// Maximum quality: full render scale, ultra shadows, quality shader,
    /// 4x MSAA, negative LOD bias.
    Ultra,
}

/// Fully-resolved render configuration produced by a `QualityPreset`.
///
/// This is the single source of truth for what the renderer actually applies.
/// Both the main renderer and the editor viewport consume the same type so
/// they can never diverge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderSettings {
    pub render_scale_percent: u32,
    pub texture_lod_bias: i32,
    pub shadow_quality: ShadowQuality,
    /// Shadow map resolution in texels (width == height). Clamped to the
    /// device's `max_texture_dimension_2d` when applied.
    pub shadow_map_resolution: u32,
    pub post_processing: bool,
    pub shader_variant: ShaderVariant,
    /// Actual MSAA sample count. Must be 1, 2, or 4.
    pub msaa_samples: u32,
}

/// User overrides applied on top of a preset. `None` means "keep the preset".
///
/// An explicit shadow quality selects the matching shadow-map resolution
/// through `EffectiveRenderSettings`; when it is absent, the preset resolution
/// is preserved.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RenderOverrides {
    pub msaa_samples: Option<u32>,
    pub shadow_quality: Option<ShadowQuality>,
}

/// Limits the renderer must honor when turning a preset into GPU resources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceRenderLimits {
    pub max_texture_dimension_2d: u32,
    /// Depth32Float without `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` only
    /// guarantees sample counts 1 and 4. When false, requested 2x MSAA becomes 1x.
    pub depth_supports_sample_count_2: bool,
}

/// Final configuration after preset values, user overrides, and GPU clamps.
///
/// This is the only configuration the renderer is allowed to consume. UI
/// labels and the raw `QualityPreset::settings()` values are not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectiveRenderSettings {
    pub render_scale_percent: u32,
    pub texture_lod_bias: i32,
    pub shadow_quality: ShadowQuality,
    /// PCF filtering parameters derived from `shadow_quality`. Carried here so
    /// the renderer never keeps a second copy of shadow quality state.
    pub shadow_filter: ShadowFilterSettings,
    pub shadow_map_resolution: u32,
    pub post_processing: bool,
    pub shader_variant: ShaderVariant,
    /// Sample count actually usable by the depth attachment on this device.
    pub msaa_samples: u32,
    /// Sample count requested before the device clamp. Diagnostics must not
    /// present this as the value in use when it differs from `msaa_samples`.
    pub requested_msaa_samples: u32,
}

/// Shadow-mapping quality level. Controls whether the shadow pass runs. When
/// explicitly selected as an override, it also selects the matching map
/// resolution; otherwise the preset resolution remains in effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShadowQuality {
    Disabled,
    Low,
    Medium,
    High,
    Ultra,
}

impl ShadowQuality {
    /// Whether the shadow pass runs and shaders may sample the shadow map.
    pub const fn pass_enabled(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// Resolution requested by an explicit quality override. `Disabled` has no
    /// resolution of its own: retaining the preset resolution avoids creating a
    /// zero-sized shadow texture while the pass is skipped.
    pub const fn override_resolution(self) -> Option<u32> {
        match self {
            Self::Disabled => None,
            Self::Low => Some(1024),
            Self::Medium => Some(2048),
            Self::High => Some(3072),
            Self::Ultra => Some(4096),
        }
    }

    /// PCF filtering configuration for this quality level. This is the single
    /// source of truth for filter parameters: it is derived here (never stored
    /// separately in the renderer) and flows through
    /// `EffectiveRenderSettings` into the light uniform each frame.
    ///
    /// Sample counts are perfect squares forming a regular grid over a fixed
    /// footprint of `filter_radius_texels` shadow texels, so every enabled
    /// tier filters over the same intended footprint and only the sample
    /// density increases. `Disabled` selects zero samples; the shadow pass is
    /// skipped entirely (`pass_enabled() == false`) and shaders additionally
    /// gate sampling on the shadow-valid flag.
    pub const fn filter_settings(self) -> ShadowFilterSettings {
        match self {
            Self::Disabled => ShadowFilterSettings {
                sample_count: 0,
                filter_radius_texels: 1.0,
            },
            Self::Low => ShadowFilterSettings {
                sample_count: 4,
                filter_radius_texels: 1.0,
            },
            Self::Medium => ShadowFilterSettings {
                sample_count: 9,
                filter_radius_texels: 1.0,
            },
            Self::High => ShadowFilterSettings {
                sample_count: 16,
                filter_radius_texels: 1.0,
            },
            Self::Ultra => ShadowFilterSettings {
                sample_count: 25,
                filter_radius_texels: 1.0,
            },
        }
    }
}

/// PCF filtering parameters derived from a `ShadowQuality` level.
///
/// `sample_count` is the number of `textureSampleCompare` calls per fragment
/// (the comparison sampler itself still applies hardware linear filtering, so
/// this is a shader-level call count, not a raw depth-compare count).
/// `filter_radius_texels` is the half-extent of the sampling footprint in
/// shadow-map texels, converted to UV space in the shader via the dynamic
/// `textureDimensions()` texel size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowFilterSettings {
    pub sample_count: u32,
    pub filter_radius_texels: f32,
}

/// Shader variant used for the scene pipeline. Higher variants add more
/// fragment work (normal mapping, PBR, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderVariant {
    Fast,
    Standard,
    Quality,
}

impl QualityPreset {
    /// Read the preset from the `ENGINE_QUALITY` environment variable.
    pub fn from_environment() -> Self {
        match std::env::var("ENGINE_QUALITY").as_deref() {
            Ok("low") | Ok("performance") => Self::Low,
            Ok("medium") | Ok("balanced") => Self::Medium,
            Ok("high") => Self::High,
            Ok("ultra") => Self::Ultra,
            _ => Self::Medium,
        }
    }

    /// Human-readable name for UI / logging.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }

    /// All presets in UI order.
    pub const ALL: [QualityPreset; 4] = [Self::Low, Self::Medium, Self::High, Self::Ultra];

    /// Resolve this preset into a concrete render configuration.
    pub const fn settings(self) -> RenderSettings {
        match self {
            Self::Low => RenderSettings {
                render_scale_percent: 70,
                texture_lod_bias: 2,
                shadow_quality: ShadowQuality::Low,
                shadow_map_resolution: 1024,
                post_processing: false,
                shader_variant: ShaderVariant::Fast,
                msaa_samples: 1,
            },
            Self::Medium => RenderSettings {
                render_scale_percent: 100,
                texture_lod_bias: 0,
                shadow_quality: ShadowQuality::Medium,
                shadow_map_resolution: 2048,
                post_processing: true,
                shader_variant: ShaderVariant::Standard,
                msaa_samples: 2,
            },
            Self::High => RenderSettings {
                render_scale_percent: 100,
                texture_lod_bias: 0,
                shadow_quality: ShadowQuality::High,
                shadow_map_resolution: 3072,
                post_processing: true,
                shader_variant: ShaderVariant::Quality,
                msaa_samples: 4,
            },
            Self::Ultra => RenderSettings {
                render_scale_percent: 100,
                texture_lod_bias: -1,
                shadow_quality: ShadowQuality::Ultra,
                shadow_map_resolution: 4096,
                post_processing: true,
                shader_variant: ShaderVariant::Quality,
                msaa_samples: 4,
            },
        }
    }

    /// Clamp a shadow map resolution to the device limit.
    pub fn clamp_shadow_resolution(resolution: u32, max_texture_dimension: u32) -> u32 {
        let limit = max_texture_dimension.max(256);
        resolution.clamp(256, limit)
    }
}

impl RenderSettings {
    /// Fold optional user overrides and device limits into one configuration.
    ///
    /// Order: preset fields, then MSAA / shadow-quality overrides (including
    /// the resolution selected by an explicit quality), then GPU clamps.
    pub fn resolve(
        self,
        overrides: RenderOverrides,
        limits: DeviceRenderLimits,
    ) -> EffectiveRenderSettings {
        let requested_msaa = overrides.msaa_samples.unwrap_or(self.msaa_samples);
        let shadow_quality = overrides.shadow_quality.unwrap_or(self.shadow_quality);
        let requested_shadow_resolution = overrides
            .shadow_quality
            .and_then(ShadowQuality::override_resolution)
            .unwrap_or(self.shadow_map_resolution);
        EffectiveRenderSettings {
            render_scale_percent: self.render_scale_percent.clamp(50, 200),
            texture_lod_bias: self.texture_lod_bias,
            shadow_quality,
            shadow_filter: shadow_quality.filter_settings(),
            shadow_map_resolution: QualityPreset::clamp_shadow_resolution(
                requested_shadow_resolution,
                limits.max_texture_dimension_2d,
            ),
            post_processing: self.post_processing,
            shader_variant: self.shader_variant,
            msaa_samples: clamp_msaa_samples(requested_msaa, limits.depth_supports_sample_count_2),
            requested_msaa_samples: normalize_msaa_request(requested_msaa),
        }
    }
}

/// Keep only the sample counts this renderer can build pipelines for.
pub fn normalize_msaa_request(sample_count: u32) -> u32 {
    match sample_count {
        2 => 2,
        4 => 4,
        _ => 1,
    }
}

/// Depth32Float guarantees [1, 4] unless the adapter explicitly supports 2x.
pub fn clamp_msaa_samples(sample_count: u32, depth_supports_sample_count_2: bool) -> u32 {
    let sample_count = normalize_msaa_request(sample_count);
    if sample_count == 2 && !depth_supports_sample_count_2 {
        1
    } else {
        sample_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_presets_have_distinct_configurations() {
        let low = QualityPreset::Low.settings();
        let medium = QualityPreset::Medium.settings();
        let high = QualityPreset::High.settings();
        let ultra = QualityPreset::Ultra.settings();

        // Each preset must differ from the next by at least one meaningful
        // quality parameter.
        assert_ne!(low.shadow_map_resolution, medium.shadow_map_resolution);
        assert_ne!(medium.shadow_map_resolution, high.shadow_map_resolution);
        assert_ne!(high.shadow_map_resolution, ultra.shadow_map_resolution);

        // Render scale: Low is reduced, others full.
        assert!(low.render_scale_percent < 100);
        assert_eq!(medium.render_scale_percent, 100);
        assert_eq!(high.render_scale_percent, 100);
        assert_eq!(ultra.render_scale_percent, 100);

        // MSAA strictly increases (non-decreasing) across presets.
        assert!(low.msaa_samples <= medium.msaa_samples);
        assert!(medium.msaa_samples <= high.msaa_samples);
        assert_eq!(high.msaa_samples, ultra.msaa_samples);

        // Shadow quality strictly increases.
        assert!(matches!(low.shadow_quality, ShadowQuality::Low));
        assert!(matches!(medium.shadow_quality, ShadowQuality::Medium));
        assert!(matches!(high.shadow_quality, ShadowQuality::High));
        assert!(matches!(ultra.shadow_quality, ShadowQuality::Ultra));
    }

    #[test]
    fn msaa_samples_are_valid() {
        for preset in QualityPreset::ALL {
            let s = preset.settings();
            assert!(
                matches!(s.msaa_samples, 1 | 2 | 4),
                "{:?} has invalid MSAA sample count {}",
                preset,
                s.msaa_samples
            );
        }
    }

    #[test]
    fn shadow_resolution_increases_monotonically() {
        let resolutions: [u32; 4] = [
            QualityPreset::Low.settings().shadow_map_resolution,
            QualityPreset::Medium.settings().shadow_map_resolution,
            QualityPreset::High.settings().shadow_map_resolution,
            QualityPreset::Ultra.settings().shadow_map_resolution,
        ];
        for w in resolutions.windows(2) {
            assert!(
                w[0] < w[1],
                "shadow resolution must increase: {:?}",
                resolutions
            );
        }
    }

    #[test]
    fn clamp_shadow_resolution_respects_device_limit() {
        assert_eq!(QualityPreset::clamp_shadow_resolution(4096, 8192), 4096);
        assert_eq!(QualityPreset::clamp_shadow_resolution(4096, 2048), 2048);
        assert_eq!(QualityPreset::clamp_shadow_resolution(1024, 512), 512);
        // Minimum floor.
        assert_eq!(QualityPreset::clamp_shadow_resolution(1, 8192), 256);
    }

    #[test]
    fn default_preset_is_medium() {
        assert_eq!(QualityPreset::default(), QualityPreset::Medium);
        assert_eq!(QualityPreset::Low.name(), "Low");
        assert_eq!(QualityPreset::Ultra.name(), "Ultra");
    }

    #[test]
    fn preset_names_are_unique() {
        let names: std::collections::HashSet<_> =
            QualityPreset::ALL.iter().map(|p| p.name()).collect();
        assert_eq!(names.len(), 4);
    }

    fn unrestricted() -> DeviceRenderLimits {
        DeviceRenderLimits {
            max_texture_dimension_2d: 8192,
            depth_supports_sample_count_2: true,
        }
    }

    fn current_style_adapter() -> DeviceRenderLimits {
        // Depth32Float without TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES.
        DeviceRenderLimits {
            max_texture_dimension_2d: 8192,
            depth_supports_sample_count_2: false,
        }
    }

    #[test]
    fn effective_presets_stay_distinct_after_device_clamps() {
        let limits = current_style_adapter();
        let resolved: Vec<_> = QualityPreset::ALL
            .iter()
            .map(|preset| {
                preset
                    .settings()
                    .resolve(RenderOverrides::default(), limits)
            })
            .collect();
        assert_eq!(resolved.len(), 4);
        for pair in resolved.windows(2) {
            assert_ne!(
                pair[0], pair[1],
                "adjacent presets collapsed to the same effective configuration"
            );
        }
        assert_eq!(resolved[0].shadow_map_resolution, 1024);
        assert_eq!(resolved[1].shadow_map_resolution, 2048);
        assert_eq!(resolved[2].shadow_map_resolution, 3072);
        assert_eq!(resolved[3].shadow_map_resolution, 4096);
        // Medium asks for 2x, but this adapter can only use 1x.
        assert_eq!(resolved[1].requested_msaa_samples, 2);
        assert_eq!(resolved[1].msaa_samples, 1);
        assert_eq!(resolved[2].msaa_samples, 4);
        assert_eq!(resolved[3].msaa_samples, 4);
    }

    #[test]
    fn manual_msaa_override_replaces_preset_but_disabled_keeps_resolution() {
        let effective = QualityPreset::Ultra.settings().resolve(
            RenderOverrides {
                msaa_samples: Some(1),
                shadow_quality: Some(ShadowQuality::Disabled),
            },
            unrestricted(),
        );
        assert_eq!(effective.msaa_samples, 1);
        assert_eq!(effective.shadow_quality, ShadowQuality::Disabled);
        // Disabled must not request a zero-sized texture.
        assert_eq!(effective.shadow_map_resolution, 4096);
        assert_ne!(effective.shadow_map_resolution, 0);
        assert_eq!(effective.texture_lod_bias, -1);
        assert_eq!(effective.shader_variant, ShaderVariant::Quality);
    }

    #[test]
    fn explicit_shadow_quality_maps_to_its_resolution() {
        let expected = [
            (ShadowQuality::Low, 1024),
            (ShadowQuality::Medium, 2048),
            (ShadowQuality::High, 3072),
            (ShadowQuality::Ultra, 4096),
        ];
        for (quality, resolution) in expected {
            assert_eq!(quality.override_resolution(), Some(resolution));
            let effective = QualityPreset::Ultra.settings().resolve(
                RenderOverrides {
                    msaa_samples: None,
                    shadow_quality: Some(quality),
                },
                unrestricted(),
            );
            assert_eq!(effective.shadow_quality, quality);
            assert_eq!(effective.shadow_map_resolution, resolution);
        }
    }

    #[test]
    fn shadow_filter_sample_counts_match_quality() {
        assert_eq!(ShadowQuality::Low.filter_settings().sample_count, 4);
        assert_eq!(ShadowQuality::Medium.filter_settings().sample_count, 9);
        assert_eq!(ShadowQuality::High.filter_settings().sample_count, 16);
        assert_eq!(ShadowQuality::Ultra.filter_settings().sample_count, 25);
        // Disabled never filters: the pass is skipped and the valid flag is 0.
        let disabled = ShadowQuality::Disabled.filter_settings();
        assert_eq!(disabled.sample_count, 0);
        assert!(!ShadowQuality::Disabled.pass_enabled());
    }

    #[test]
    fn shadow_filter_samples_are_perfect_squares_with_shared_footprint() {
        // 4/9/16/25 are perfect squares so the shader can lay them out on a
        // regular grid; the radius is identical across enabled tiers so higher
        // quality increases sample density inside the same footprint instead
        // of widening (softening) the filter.
        for quality in [
            ShadowQuality::Low,
            ShadowQuality::Medium,
            ShadowQuality::High,
            ShadowQuality::Ultra,
        ] {
            let filter = quality.filter_settings();
            let side = (filter.sample_count as f32).sqrt() as u32;
            assert_eq!(
                side * side,
                filter.sample_count,
                "{quality:?} sample count must be a perfect square"
            );
            assert_eq!(
                filter.filter_radius_texels, 1.0,
                "{quality:?} must keep the shared 1-texel filter footprint"
            );
        }
    }

    #[test]
    fn effective_settings_carry_derived_shadow_filter() {
        // No override: the filter follows the preset's shadow quality.
        for preset in QualityPreset::ALL {
            let settings = preset.settings();
            let effective = settings.resolve(RenderOverrides::default(), unrestricted());
            assert_eq!(
                effective.shadow_filter,
                settings.shadow_quality.filter_settings()
            );
        }

        // Explicit override: the filter follows the overridden quality, and
        // the resolution mapping is unchanged.
        let effective = QualityPreset::Ultra.settings().resolve(
            RenderOverrides {
                msaa_samples: None,
                shadow_quality: Some(ShadowQuality::Low),
            },
            unrestricted(),
        );
        assert_eq!(effective.shadow_filter.sample_count, 4);
        assert_eq!(effective.shadow_map_resolution, 1024);

        // Disabled: zero samples, pass skipped, but the preset resolution is
        // preserved (no zero-sized texture, no fake filtering resolution).
        let effective = QualityPreset::Ultra.settings().resolve(
            RenderOverrides {
                msaa_samples: None,
                shadow_quality: Some(ShadowQuality::Disabled),
            },
            unrestricted(),
        );
        assert_eq!(effective.shadow_filter.sample_count, 0);
        assert!(!effective.shadow_quality.pass_enabled());
        assert_eq!(effective.shadow_map_resolution, 4096);
    }

    #[test]
    fn disabled_shadow_quality_skips_pass_and_sampling() {
        assert!(!ShadowQuality::Disabled.pass_enabled());
        for quality in [
            ShadowQuality::Low,
            ShadowQuality::Medium,
            ShadowQuality::High,
            ShadowQuality::Ultra,
        ] {
            assert!(quality.pass_enabled());
        }
    }

    #[test]
    fn explicit_shadow_quality_overrides_preset_resolution_both_ways() {
        let low_from_ultra = QualityPreset::Ultra.settings().resolve(
            RenderOverrides {
                msaa_samples: None,
                shadow_quality: Some(ShadowQuality::Low),
            },
            unrestricted(),
        );
        assert_eq!(low_from_ultra.shadow_map_resolution, 1024);

        let ultra_from_low = QualityPreset::Low.settings().resolve(
            RenderOverrides {
                msaa_samples: None,
                shadow_quality: Some(ShadowQuality::Ultra),
            },
            unrestricted(),
        );
        assert_eq!(ultra_from_low.shadow_map_resolution, 4096);
    }

    #[test]
    fn absent_shadow_quality_override_preserves_preset_resolution() {
        for preset in QualityPreset::ALL {
            let settings = preset.settings();
            let effective = settings.resolve(RenderOverrides::default(), unrestricted());
            assert_eq!(effective.shadow_quality, settings.shadow_quality);
            assert_eq!(
                effective.shadow_map_resolution,
                settings.shadow_map_resolution
            );
        }
    }

    #[test]
    fn explicit_quality_resolution_is_clamped_by_device_limit() {
        let limits = DeviceRenderLimits {
            max_texture_dimension_2d: 2048,
            depth_supports_sample_count_2: true,
        };
        let effective = QualityPreset::Low.settings().resolve(
            RenderOverrides {
                msaa_samples: None,
                shadow_quality: Some(ShadowQuality::Ultra),
            },
            limits,
        );
        assert_eq!(effective.shadow_quality, ShadowQuality::Ultra);
        assert_eq!(effective.shadow_map_resolution, 2048);
    }

    #[test]
    fn shadow_resolution_uses_the_real_device_limit() {
        let limits = DeviceRenderLimits {
            max_texture_dimension_2d: 2048,
            depth_supports_sample_count_2: true,
        };
        let high = QualityPreset::High
            .settings()
            .resolve(RenderOverrides::default(), limits);
        let ultra = QualityPreset::Ultra
            .settings()
            .resolve(RenderOverrides::default(), limits);
        assert_eq!(high.shadow_map_resolution, 2048);
        assert_eq!(ultra.shadow_map_resolution, 2048);
        // The clamp must not erase the rest of the preset difference.
        assert_ne!(high.texture_lod_bias, ultra.texture_lod_bias);
        assert_ne!(high.shadow_quality, ultra.shadow_quality);
    }

    #[test]
    fn two_sample_msaa_is_kept_only_when_depth_supports_it() {
        let requested = QualityPreset::Medium.settings();
        let supported = requested.resolve(RenderOverrides::default(), unrestricted());
        let unsupported = requested.resolve(RenderOverrides::default(), current_style_adapter());
        assert_eq!(supported.msaa_samples, 2);
        assert_eq!(unsupported.msaa_samples, 1);
        assert_eq!(unsupported.requested_msaa_samples, 2);
    }
}
