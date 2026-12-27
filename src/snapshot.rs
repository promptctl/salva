//! Only state that survives a completed step belongs in a checkpoint.
//! The first step rebuilds the grid, contacts and DFSPH iteration buffers.
use crate::solver::{
    DFSPHSolver, DfsphParameters, NonPressureForce, PressureSolver, XSPHViscosity,
};
use serde::{ser::Error, Deserialize, Deserializer, Serialize, Serializer};
use std::any::Any;

pub(crate) mod grid {
    use crate::geometry::{HGrid, HGridEntry};
    use crate::math::Real;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(grid: &HGrid<HGridEntry>, s: S) -> Result<S::Ok, S::Error> {
        grid.cell_width().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<HGrid<HGridEntry>, D::Error> {
        Real::deserialize(d).map(HGrid::new)
    }
}

// Check the concrete kernel types as well. A custom kernel may expose
// identical DFSPH parameters while producing a different next step.
impl Serialize for dyn PressureSolver + Send + Sync {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (self as &dyn Any)
            .downcast_ref::<DFSPHSolver>()
            .ok_or_else(|| S::Error::custom("Snapshots require DFSPH with cubic spline kernels"))?
            .parameters()
            .serialize(s)
    }
}

impl<'de> Deserialize<'de> for Box<dyn PressureSolver + Send + Sync> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let solver: DFSPHSolver = DFSPHSolver::with_parameters(DfsphParameters::deserialize(d)?);
        Ok(Box::new(solver))
    }
}

impl Serialize for dyn NonPressureForce {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (self as &dyn Any)
            .downcast_ref::<XSPHViscosity>()
            .ok_or_else(|| S::Error::custom("Unsupported non-pressure force in snapshot"))?
            .serialize(s)
    }
}

impl<'de> Deserialize<'de> for Box<dyn NonPressureForce> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(Box::new(XSPHViscosity::deserialize(d)?))
    }
}

#[cfg(all(test, feature = "dim2"))]
mod tests {
    use super::*;
    use crate::integrations::rapier::{ColliderSampling, FluidsPipeline};
    use crate::math::Vector;
    use crate::object::{Boundary, Fluid};
    use crate::solver::ArtificialViscosity;
    use rapier::prelude::{ColliderBuilder, ColliderSet, RigidBodySet};

    fn drop() -> Fluid {
        Fluid::new(
            vec![Vector::new(0.0, 0.04)],
            0.025,
            1000.0,
            Default::default(),
        )
    }

    #[test]
    fn fresh_pipeline_preserves_interval_order_and_next_handles() {
        let mut a = FluidsPipeline::new(0.025, 2.0);
        let mut fluid = drop();
        fluid
            .nonpressure_forces
            .push(Box::new(XSPHViscosity::new(0.5, 1.0)));
        fluid.velocities[0].x = 0.3;
        let live = a.liquid_world.add_fluid(fluid);
        let mut colliders = ColliderSet::new();
        let mut bodies = RigidBodySet::new();
        for i in 0..4 {
            let h = colliders.insert(ColliderBuilder::cuboid(1.0, 0.1));
            let b = a
                .liquid_world
                .add_boundary(Boundary::new(vec![], Default::default()));
            let pt = Vector::new(i as crate::math::Real * 0.04 - 0.06, 0.0);
            let _ = a
                .coupling
                .register_coupling(b, h, ColliderSampling::StaticSampling(vec![pt]));
        }
        let advance = |p: &mut FluidsPipeline, bodies: &mut RigidBodySet| {
            p.step(&rapier::math::Vector::ZERO, 1.0 / 120.0, &colliders, bodies);
        };
        advance(&mut a, &mut bodies);
        let first = a.liquid_world.add_fluid(drop());
        let second = a.liquid_world.add_fluid(drop());
        let _ = a.liquid_world.remove_fluid(first);
        let _ = a.liquid_world.remove_fluid(second);
        let mut b: FluidsPipeline = bincode::deserialize(&bincode::serialize(&a).unwrap()).unwrap();
        assert!(a.coupling.entries.keys().eq(b.coupling.entries.keys()));
        for _ in 0..8 {
            advance(&mut a, &mut bodies);
            advance(&mut b, &mut bodies);
            assert_eq!(
                a.liquid_world.fluids()[live].positions,
                b.liquid_world.fluids()[live].positions
            );
            assert_eq!(
                a.liquid_world.fluids()[live].velocities,
                b.liquid_world.fluids()[live].velocities
            );
        }
        for _ in 0..2 {
            assert_eq!(
                a.liquid_world.add_fluid(drop()),
                b.liquid_world.add_fluid(drop())
            );
        }
        assert!(b.liquid_world.fluids().get(first).is_none());
        assert!(b.liquid_world.fluids().get(second).is_none());
    }

    #[test]
    fn unknown_force_cannot_be_silently_lost() {
        let mut p = FluidsPipeline::new(0.025, 2.0);
        let mut fluid = drop();
        fluid
            .nonpressure_forces
            .push(Box::new(ArtificialViscosity::new(0.5, 1.0)));
        let _ = p.liquid_world.add_fluid(fluid);
        assert!(bincode::serialize(&p).is_err());
    }
}
