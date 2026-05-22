// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Sergio Ariel Solis and Juan Patricio Marchetto

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AssocMemoryObject {
    /// Legacy/direct association: previous source maps to current source.
    LiteralPair,
    /// V0 redesign: similar state/input maps to the latent transition that helped the solve.
    LatentTransition,
    /// Future slow-memory object: similar state/input maps to a consolidated attractor hint.
    AttractorHint,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum TransitionKeySource {
    /// Query/write key is built from the previous recurrent state and current token input.
    PrevStateAndInput,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum TransitionValueSource {
    /// Value is built from the solved state and the recurrent-state delta.
    SolvedStateAndDelta,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum TransitionReadPoint {
    /// Read memory before the DEQ solve so the retrieval can condition the attractor search.
    BeforeSolve,
    /// Probe/read after the solve and before pooling; useful to validate the memory object
    /// before splitting the serial DEQ shader.
    AfterSolveBeforePool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum TransitionWritePoint {
    /// Write only after the DEQ solve, when z* and h_next - h_prev are known.
    AfterSolve,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AssocTransitionMemoryContract {
    pub object: AssocMemoryObject,
    pub key_source: TransitionKeySource,
    pub value_source: TransitionValueSource,
    pub read_point: TransitionReadPoint,
    pub write_point: TransitionWritePoint,
}

impl AssocTransitionMemoryContract {
    pub fn latent_transition_v0() -> Self {
        Self {
            object: AssocMemoryObject::LatentTransition,
            key_source: TransitionKeySource::PrevStateAndInput,
            value_source: TransitionValueSource::SolvedStateAndDelta,
            read_point: TransitionReadPoint::BeforeSolve,
            write_point: TransitionWritePoint::AfterSolve,
        }
    }

    pub fn latent_transition_probe_v0() -> Self {
        Self {
            object: AssocMemoryObject::LatentTransition,
            key_source: TransitionKeySource::PrevStateAndInput,
            value_source: TransitionValueSource::SolvedStateAndDelta,
            read_point: TransitionReadPoint::AfterSolveBeforePool,
            write_point: TransitionWritePoint::AfterSolve,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latent_transition_v0_has_causal_read_write_order() {
        let contract = AssocTransitionMemoryContract::latent_transition_v0();

        assert_eq!(contract.object, AssocMemoryObject::LatentTransition);
        assert_eq!(contract.read_point, TransitionReadPoint::BeforeSolve);
        assert_eq!(contract.write_point, TransitionWritePoint::AfterSolve);
    }

    #[test]
    fn latent_transition_probe_v0_marks_post_solve_read() {
        let contract = AssocTransitionMemoryContract::latent_transition_probe_v0();

        assert_eq!(contract.object, AssocMemoryObject::LatentTransition);
        assert_eq!(
            contract.read_point,
            TransitionReadPoint::AfterSolveBeforePool
        );
        assert_eq!(contract.write_point, TransitionWritePoint::AfterSolve);
    }
}
