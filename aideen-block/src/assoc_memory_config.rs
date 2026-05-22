use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct AssocMemoryShaderConfig {
    pub banks: u32,
    pub read_beta: f64,
    pub write_min_mass: f64,
    pub rel_value_mix: f64,
    pub write_budget: f64,
    pub transition_gate: bool,
    pub slot_anchor: bool,
    pub reuse_match: bool,
    pub slot_stripe: bool,
    pub slot_owner: bool,
    pub hash_lane: bool,
    pub hash_replica: bool,
    pub read_slot_prior: bool,
    pub tie_qk: bool,
    pub conf_read: bool,
    pub hard_read: bool,
    pub linear_write: bool,
    pub to_fpm_scale: f64,
    pub protect_occupied: bool,
    pub suppress_value_source: bool,
    pub salience_replace: bool,
    pub post_hstar: bool,
    pub read_enabled: bool,
    pub event_gate: bool,
    pub oracle_write_positions: bool,
    pub oracle_force_write: bool,
    pub oracle_prefix_pairs: u32,
    pub persistent: bool,
    pub transition_memory: bool,
    pub transition_probe: bool,
    pub transition_read_mix: f64,
    pub transition_write_mass: f64,
}

impl AssocMemoryShaderConfig {
    pub const RANK: u32 = 32;

    pub fn from_env() -> Self {
        Self {
            banks: env_u32("AIDEEN_ASSOC_BANKS", 1).clamp(1, 32),
            read_beta: env_f64("AIDEEN_ASSOC_READ_BETA", 1.0).clamp(0.05, 16.0),
            write_min_mass: env_f64("AIDEEN_ASSOC_WRITE_MIN_MASS", 0.0).clamp(0.0, 1.0),
            rel_value_mix: env_f64("AIDEEN_ASSOC_REL_VALUE_MIX", 1.0).clamp(0.0, 1.0),
            write_budget: env_f64("AIDEEN_ASSOC_WRITE_BUDGET", 0.0).clamp(0.0, 32.0),
            transition_gate: env_bool("AIDEEN_ASSOC_TRANSITION_GATE", false),
            slot_anchor: env_bool("AIDEEN_ASSOC_SLOT_ANCHOR", false),
            reuse_match: env_bool("AIDEEN_ASSOC_REUSE_MATCH", false),
            slot_stripe: env_bool("AIDEEN_ASSOC_SLOT_STRIPE", false),
            slot_owner: env_bool("AIDEEN_ASSOC_SLOT_OWNER", false),
            hash_lane: env_bool("AIDEEN_ASSOC_HASH_LANE", false),
            hash_replica: env_bool("AIDEEN_ASSOC_HASH_REPLICA", false),
            read_slot_prior: env_bool("AIDEEN_ASSOC_READ_SLOT_PRIOR", true),
            tie_qk: env_bool("AIDEEN_ASSOC_TIE_QK", false),
            conf_read: env_bool("AIDEEN_ASSOC_CONF_READ", false),
            hard_read: env_bool("AIDEEN_ASSOC_HARD_READ", true),
            linear_write: env_bool("AIDEEN_ASSOC_LINEAR_WRITE", true),
            to_fpm_scale: env_f64("AIDEEN_ASSOC_TO_FPM_SCALE", 0.02).clamp(0.0, 1.0),
            protect_occupied: env_bool("AIDEEN_ASSOC_PROTECT_OCCUPIED", true),
            suppress_value_source: env_bool("AIDEEN_ASSOC_SUPPRESS_VALUE_SOURCE", true),
            salience_replace: env_bool("AIDEEN_ASSOC_SALIENCE_REPLACE", false),
            post_hstar: env_bool("AIDEEN_ASSOC_POST_HSTAR", false),
            read_enabled: env_bool("AIDEEN_ASSOC_READ", true),
            event_gate: env_bool("AIDEEN_ASSOC_EVENT_GATE", false),
            oracle_write_positions: env_bool("AIDEEN_ASSOC_ORACLE_WRITE_POS", false)
                || env_bool("AIDEEN_ASSOC_ORACLE_WRITE_POSITIONS", false),
            oracle_force_write: env_bool("AIDEEN_ASSOC_ORACLE_FORCE_WRITE", false),
            oracle_prefix_pairs: env_u32(
                "AIDEEN_ASSOC_ORACLE_PREFIX_PAIRS",
                env_u32("AR_PAIRS_PER_SEQ", 0),
            )
            .min(32),
            persistent: env_bool("AIDEEN_ASSOC_PERSISTENT", false),
            transition_memory: env_bool("AIDEEN_ASSOC_TRANSITION_MEMORY", false),
            transition_probe: env_bool("AIDEEN_ASSOC_TRANSITION_PROBE", false),
            transition_read_mix: env_f64("AIDEEN_ASSOC_TRANSITION_READ_MIX", 1.0).clamp(0.0, 8.0),
            transition_write_mass: env_f64("AIDEEN_ASSOC_TRANSITION_WRITE_MASS", 0.25)
                .clamp(0.0, 1.0),
        }
    }

    pub fn insert_transition_constants(&self, constants: &mut HashMap<String, f64>) {
        constants.insert("ASSOC_TRANSITION_BANKS".to_string(), self.banks as f64);
        constants.insert(
            "ENABLE_ASSOC_TRANSITION_MEMORY".to_string(),
            as_f64(self.transition_memory),
        );
        constants.insert(
            "ASSOC_TRANSITION_READ_MIX".to_string(),
            self.transition_read_mix,
        );
        constants.insert(
            "ASSOC_TRANSITION_WRITE_MASS".to_string(),
            self.transition_write_mass,
        );
    }

    pub fn insert_slot_coord_constants(&self, constants: &mut HashMap<String, f64>) {
        self.insert_forward_backward_common(constants);
        constants.insert(
            "ENABLE_ASSOC_TRANSITION_MEMORY".to_string(),
            as_f64(self.transition_memory),
        );
        constants.insert(
            "ENABLE_ASSOC_READ_SLOT_PRIOR".to_string(),
            as_f64(self.read_slot_prior),
        );
        constants.insert(
            "ENABLE_ASSOC_LINEAR_WRITE".to_string(),
            as_f64(self.linear_write),
        );
        constants.insert("ASSOC_TO_FPM_SCALE".to_string(), self.to_fpm_scale);
        constants.insert(
            "ENABLE_ASSOC_POST_HSTAR".to_string(),
            as_f64(self.post_hstar),
        );
        constants.insert(
            "ENABLE_ASSOC_PERSISTENT".to_string(),
            as_f64(self.persistent),
        );
    }

    pub fn insert_update_constants(&self, constants: &mut HashMap<String, f64>) {
        self.insert_forward_backward_common(constants);
    }

    pub fn insert_retain_backward_constants(&self, constants: &mut HashMap<String, f64>) {
        self.insert_forward_backward_common(constants);
    }

    fn insert_forward_backward_common(&self, constants: &mut HashMap<String, f64>) {
        constants.insert("ASSOC_BANKS".to_string(), self.banks as f64);
        constants.insert("ASSOC_RANK".to_string(), Self::RANK as f64);
        constants.insert("ASSOC_READ_BETA".to_string(), self.read_beta);
        constants.insert("ASSOC_WRITE_MIN_MASS".to_string(), self.write_min_mass);
        constants.insert("ASSOC_REL_VALUE_MIX".to_string(), self.rel_value_mix);
        constants.insert("ASSOC_WRITE_BUDGET".to_string(), self.write_budget);
        constants.insert(
            "ENABLE_ASSOC_TRANSITION_GATE".to_string(),
            as_f64(self.transition_gate),
        );
        constants.insert(
            "ENABLE_ASSOC_SLOT_ANCHOR".to_string(),
            as_f64(self.slot_anchor),
        );
        constants.insert(
            "ENABLE_ASSOC_REUSE_MATCH".to_string(),
            as_f64(self.reuse_match),
        );
        constants.insert(
            "ENABLE_ASSOC_SLOT_STRIPE".to_string(),
            as_f64(self.slot_stripe),
        );
        constants.insert(
            "ENABLE_ASSOC_SLOT_OWNER".to_string(),
            as_f64(self.slot_owner),
        );
        constants.insert("ENABLE_ASSOC_HASH_LANE".to_string(), as_f64(self.hash_lane));
        constants.insert(
            "ENABLE_ASSOC_HASH_REPLICA".to_string(),
            as_f64(self.hash_replica),
        );
        constants.insert("ENABLE_ASSOC_TIE_QK".to_string(), as_f64(self.tie_qk));
        constants.insert("ENABLE_ASSOC_CONF_READ".to_string(), as_f64(self.conf_read));
        constants.insert("ENABLE_ASSOC_HARD_READ".to_string(), as_f64(self.hard_read));
        constants.insert("ENABLE_ASSOC_READ".to_string(), as_f64(self.read_enabled));
        constants.insert(
            "ENABLE_ASSOC_EVENT_GATE".to_string(),
            as_f64(self.event_gate),
        );
        constants.insert(
            "ENABLE_ASSOC_PROTECT_OCCUPIED".to_string(),
            as_f64(self.protect_occupied),
        );
        constants.insert(
            "ENABLE_ASSOC_SUPPRESS_VALUE_SOURCE".to_string(),
            as_f64(self.suppress_value_source),
        );
        constants.insert(
            "ENABLE_ASSOC_SALIENCE_REPLACE".to_string(),
            as_f64(self.salience_replace),
        );
        constants.insert(
            "ENABLE_ASSOC_ORACLE_WRITE_POSITIONS".to_string(),
            as_f64(self.oracle_write_positions),
        );
        constants.insert(
            "ENABLE_ASSOC_ORACLE_FORCE_WRITE".to_string(),
            as_f64(self.oracle_force_write),
        );
        constants.insert(
            "ASSOC_ORACLE_PREFIX_PAIRS".to_string(),
            self.oracle_prefix_pairs as f64,
        );
    }
}

fn env_bool(name: &str, default: bool) -> bool {
    std::env::var(name)
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(default)
}

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(default)
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .unwrap_or(default)
}

fn as_f64(value: bool) -> f64 {
    if value {
        1.0
    } else {
        0.0
    }
}
