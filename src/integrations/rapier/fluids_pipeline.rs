use crate::coupling::CouplingManager;
use crate::geometry::{HGrid, HGridEntry};
use crate::object::{BoundaryHandle, BoundarySet, Fluid};
use crate::solver::{DFSPHSolver, DfsphParameters, PressureSolver};
use crate::TimestepManager;
use crate::{math, LiquidWorld};
use approx::AbsDiffEq;
use indexmap::IndexMap;
use na::Unit;
use rapier::dynamics::{
    RigidBody, RigidBodyHandle, RigidBodyMassProps, RigidBodySet, RigidBodyVelocity,
};
use rapier::geometry::{ColliderHandle, ColliderSet};
use rapier::math::Vector as RapierVector;
use rapier::parry::bounding_volume::BoundingVolume;
use rapier::parry::shape::FeatureId;
use std::sync::{Arc, RwLock};

#[cfg(feature = "dim2")]
fn salva_to_rapier_vector(v: math::Vector<math::Real>) -> RapierVector {
    RapierVector::new(v.x, v.y)
}

#[cfg(feature = "dim3")]
fn salva_to_rapier_vector(v: math::Vector<math::Real>) -> RapierVector {
    RapierVector::new(v.x, v.y, v.z)
}

#[cfg(feature = "dim2")]
fn rapier_to_salva_vector(v: RapierVector) -> math::Vector<math::Real> {
    math::Vector::new(v.x, v.y)
}

#[cfg(feature = "dim3")]
fn rapier_to_salva_vector(v: RapierVector) -> math::Vector<math::Real> {
    math::Vector::new(v.x, v.y, v.z)
}

/// Pipeline for particle-based fluid simulation.
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct FluidsPipeline {
    // FIXME: keep these public?
    /// The liquid world responsible for the actual fluid simulation.
    pub liquid_world: LiquidWorld,
    /// Set of couplings between fluids and rigid-bodies.
    pub coupling: ColliderCouplingSet,
}

impl FluidsPipeline {
    /// Initialize a new pipeline for fluids simulation.
    ///
    /// # Parameters
    ///
    /// - `particle_radius`: the radius of every particle for the fluid simulation.
    /// - `smoothing_factor`: the smoothing factor used to compute the SPH kernel radius.
    ///    The kernel radius will be computed as `particle_radius * smoothing_factor * 2.0.
    pub fn new(particle_radius: math::Real, smoothing_factor: math::Real) -> Self {
        Self::new_with_boundary_coef(particle_radius, smoothing_factor, na::one::<math::Real>())
    }

    /// Initialize a new pipeline with custom DFSPH solver parameters.
    pub fn new_with_dfsph_parameters(
        particle_radius: math::Real,
        smoothing_factor: math::Real,
        dfsph_parameters: DfsphParameters,
    ) -> Self {
        let dfsph: DFSPHSolver = DFSPHSolver::with_parameters(dfsph_parameters);
        Self::new_with_solver(dfsph, particle_radius, smoothing_factor)
    }

    /// Initialize a new pipeline for fluids simulation with a custom boundary force coefficient.
    ///
    /// # Parameters
    ///
    /// - `particle_radius`: the radius of every particle for the fluid simulation.
    /// - `smoothing_factor`: the smoothing factor used to compute the SPH kernel radius.
    ///    The kernel radius will be computed as `particle_radius * smoothing_factor * 2.0.
    /// - `boundary_force_coefficient`: coefficient applied when transmitting forces from fluids to boundaries.
    ///    Use 1.0 for full force, 0.5 for half force, etc.
    pub fn new_with_boundary_coef(
        particle_radius: math::Real,
        smoothing_factor: math::Real,
        boundary_force_coefficient: math::Real,
    ) -> Self {
        let dfsph: DFSPHSolver = DFSPHSolver::new();
        Self::new_with_solver_and_boundary_coef(
            dfsph,
            particle_radius,
            smoothing_factor,
            boundary_force_coefficient,
        )
    }

    /// Initialize a new pipeline with a custom pressure solver.
    pub fn new_with_solver(
        solver: impl PressureSolver + Send + Sync + 'static,
        particle_radius: math::Real,
        smoothing_factor: math::Real,
    ) -> Self {
        Self::new_with_solver_and_boundary_coef(
            solver,
            particle_radius,
            smoothing_factor,
            na::one::<math::Real>(),
        )
    }

    /// Initialize a new pipeline with a custom pressure solver and boundary force coefficient.
    pub fn new_with_solver_and_boundary_coef(
        solver: impl PressureSolver + Send + Sync + 'static,
        particle_radius: math::Real,
        smoothing_factor: math::Real,
        boundary_force_coefficient: math::Real,
    ) -> Self {
        Self {
            liquid_world: LiquidWorld::new(
                solver,
                particle_radius,
                smoothing_factor,
                boundary_force_coefficient,
            ),
            coupling: ColliderCouplingSet::new(),
        }
    }

    /// Current DFSPH tuning parameters, if this pipeline uses DFSPH.
    pub fn dfsph_parameters(&self) -> Option<DfsphParameters> {
        self.liquid_world.dfsph_parameters()
    }

    /// Set DFSPH tuning parameters if this pipeline uses DFSPH.
    pub fn set_dfsph_parameters(&mut self, parameters: DfsphParameters) -> bool {
        self.liquid_world.set_dfsph_parameters(parameters)
    }

    /// Advances the fluid simulation by `dt` seconds.
    ///
    /// All the fluid particles will be affected by an acceleration equal to `gravity`.
    /// This `step` function may apply forces to some rigid-bodies that interact with fluids.
    /// However, it will not integrate these forces. Use the `PhysicsPipeline` for this integration.
    pub fn step(
        &mut self,
        gravity: &RapierVector,
        dt: math::Real,
        colliders: &ColliderSet,
        bodies: &mut RigidBodySet,
    ) {
        let gravity = rapier_to_salva_vector(*gravity);
        self.liquid_world.step_with_coupling(
            dt,
            &gravity,
            &mut self.coupling.as_manager_mut(colliders, bodies),
        )
    }
}

/// The way a collider is coupled to a boundary object.
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub enum ColliderSampling {
    /// The collider shape is approximated with the given sample points in local-space.
    ///
    /// It is recommended that those points are separated by a distance smaller or equal to twice
    /// the particle radius used to initialize the LiquidWorld.
    StaticSampling(Vec<math::Vector<math::Real>>),
    /// The collider shape is approximated by a dynamic set of points automatically computed based on contacts with fluid particles.
    DynamicContactSampling,
}

#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct ColliderCouplingEntry {
    pub sampling_method: ColliderSampling,
    pub boundary: BoundaryHandle,
    #[cfg_attr(feature = "snapshot", serde(skip))]
    features: Vec<FeatureId>,
}

/// Structure managing all the coupling between colliders from rapier with boundaries and fluids from salva.
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct ColliderCouplingSet {
    /// Registration order determines the order of projections and reaction impulses.
    pub entries: IndexMap<ColliderHandle, ColliderCouplingEntry>,
}

impl ColliderCouplingSet {
    /// Create a new collider coupling manager.
    pub fn new() -> Self {
        Self {
            entries: IndexMap::new(),
        }
    }

    /// Register a coupling between a boundary and a collider.
    /// There can be only up to one coupling between a collider and a boundary object. If a coupling
    /// already exists for this collider when calling this function, the handle of the previously coupled
    /// boundary is returned.
    pub fn register_coupling(
        &mut self,
        boundary: BoundaryHandle,
        collider: ColliderHandle,
        sampling_method: ColliderSampling,
    ) -> Option<BoundaryHandle> {
        let old = self.entries.insert(
            collider,
            ColliderCouplingEntry {
                sampling_method,
                boundary,
                features: Vec::new(),
            },
        );

        old.map(|e| e.boundary)
    }

    /// Unregister a coupling between a boundary and a collider.
    /// Note that this does not remove the boundary itself from the liquid world.
    /// Returns the handle of the boundary this collider was coupled with.
    pub fn unregister_coupling(&mut self, collider: ColliderHandle) -> Option<BoundaryHandle> {
        let deleted = self.entries.shift_remove(&collider);
        deleted.map(|e| e.boundary)
    }

    /// Use this collider coupling set as a coupling manager.
    pub fn as_manager_mut<'a>(
        &'a mut self,
        colliders: &'a ColliderSet,
        bodies: &'a mut RigidBodySet,
    ) -> ColliderCouplingManager<'a> {
        ColliderCouplingManager {
            responses: IndexMap::new(),
            coupling: self,
            colliders,
            bodies,
        }
    }
}

/// A manager for coupling colliders from rapier2d/rapier3D with the boundary
/// objects from salva.
pub struct ColliderCouplingManager<'a> {
    responses: IndexMap<RigidBodyHandle, Arc<Response>>,
    coupling: &'a mut ColliderCouplingSet,
    colliders: &'a ColliderSet,
    bodies: &'a mut RigidBodySet,
}

// One trial velocity per dynamic body, shared by all of its boundaries.
// DFSPH iterations must see the reaction from the preceding iteration.
// The completed velocity is committed once, before any other force models.
pub(crate) struct Response {
    mass: RigidBodyMassProps,
    velocity: RwLock<RigidBodyVelocity<math::Real>>,
    coefficient: math::Real,
}

impl Response {
    fn new(body: &RigidBody, coefficient: math::Real) -> Self {
        Self {
            mass: body.mass_properties().clone(),
            velocity: RwLock::new(*body.vels()),
            coefficient,
        }
    }

    pub(crate) fn velocity_at(&self, pos: math::Vector<math::Real>) -> math::Vector<math::Real> {
        rapier_to_salva_vector(
            self.velocity
                .read()
                .unwrap()
                .velocity_at_point(salva_to_rapier_vector(pos), self.mass.world_com),
        )
    }

    // Split the requested relative velocity change using the two effective
    // masses along its direction. Rapier supplies the response of the contact
    // point, including rotational inertia and locked axes.
    pub(crate) fn exchange(
        &self,
        pos: math::Vector<math::Real>,
        delta: math::Vector<math::Real>,
        mass: math::Real,
    ) -> math::Vector<math::Real> {
        let length2 = delta.norm_squared();
        if length2 == 0.0 {
            return delta;
        }
        let point = salva_to_rapier_vector(pos);
        let direction = salva_to_rapier_vector(delta);
        let mut response = RigidBodyVelocity::zero();
        response.apply_impulse_at_point(&self.mass, direction, point);
        let inverse_mass = response
            .velocity_at_point(point, self.mass.world_com)
            .dot(direction)
            / length2;
        let scale = 1.0 / (1.0 + mass * self.coefficient * inverse_mass);
        self.velocity.write().unwrap().apply_impulse_at_point(
            &self.mass,
            direction * (-mass * self.coefficient * scale),
            point,
        );
        delta * scale
    }
}

impl<'a> CouplingManager for ColliderCouplingManager<'a> {
    fn update_boundaries(
        &mut self,
        timestep: &TimestepManager,
        h: math::Real,
        particle_radius: math::Real,
        hgrid: &HGrid<HGridEntry>,
        fluids: &mut [Fluid],
        boundaries: &mut BoundarySet,
        force_coefficient: math::Real,
    ) {
        let bodies = &self.bodies;
        let responses = &mut self.responses;
        let colliders = self.colliders;
        self.coupling.entries.retain(|handle, coupling| {
            // The grid includes every boundary, even if its collider was removed
            // as a side effect of removing the parent body.
            let Some(collider) = colliders.get(*handle) else {
                let _ = boundaries.remove(coupling.boundary);
                return false;
            };
            let Some(boundary) = boundaries.get_mut(coupling.boundary) else {
                return false;
            };
            // Update the boundary's ability to receive forces.
            let body = collider.parent().and_then(|p| bodies.get(p));
            boundary.response = collider.parent().and_then(|parent| {
                let body = bodies.get(parent).filter(|b| b.is_dynamic())?;
                Some(
                    responses
                        .entry(parent)
                        .or_insert_with(|| Arc::new(Response::new(body, force_coefficient)))
                        .clone(),
                )
            });
            if boundary.response.is_some() {
                let _ = boundary
                    .forces
                    .get_or_insert_with(|| RwLock::new(Vec::new()));
            } else {
                boundary.forces = None;
            }

            // Update positions and velocities.
            boundary.positions.clear();
            boundary.velocities.clear();
            boundary.volumes.clear();
            coupling.features.clear();

            match &coupling.sampling_method {
                ColliderSampling::StaticSampling(points) => {
                    for pt in points {
                        let rapier_pt = salva_to_rapier_vector(*pt);
                        let world_pt = collider.position() * rapier_pt;
                        boundary.positions.push(rapier_to_salva_vector(world_pt));
                    }

                    boundary
                        .volumes
                        .resize(points.len(), na::zero::<math::Real>());
                }
                ColliderSampling::DynamicContactSampling => {
                    let prediction = h * na::convert::<_, math::Real>(0.5);
                    let margin = particle_radius * na::convert::<_, math::Real>(0.1);
                    let collider_pos = collider.position();
                    let aabb = collider
                        .shape()
                        .compute_aabb(&collider_pos)
                        .loosened(h + prediction);
                    let mins = rapier_to_salva_vector(aabb.mins);
                    let maxs = rapier_to_salva_vector(aabb.maxs);

                    for particle in hgrid
                        .cells_intersecting_aabb(&mins, &maxs)
                        .flat_map(|e| e.1)
                    {
                        match particle {
                            HGridEntry::FluidParticle(fluid_id, particle_id) => {
                                let fluid = &mut fluids[*fluid_id];

                                // Check interaction groups between this fluid and the boundary.
                                // Use the fluid's interaction groups explicitly to mirror checks
                                // performed elsewhere in the codebase.
                                let fluid_groups = fluid.interaction_groups;
                                let boundary_groups = boundary.interaction_groups;

                                if !fluid_groups.test(boundary_groups) {
                                    continue;
                                }

                                // Select the nearest face at the current position. The
                                // predicted endpoint can already be nearer the far face,
                                // sending a particle through a thin wall.
                                let pos = fluid.positions[*particle_id];
                                let point = salva_to_rapier_vector(pos);
                                if !aabb.contains_local_point(point) {
                                    continue;
                                }
                                let (proj, feature) = collider
                                    .shape()
                                    .project_point_and_get_feature(&collider_pos, point);
                                let sample = rapier_to_salva_vector(proj.point);
                                if let Some((normal, distance)) = Unit::try_new_and_get(
                                    pos - sample,
                                    math::Real::default_epsilon(),
                                ) {
                                    if !proj.is_inside && distance > h + prediction {
                                        continue;
                                    }
                                    let wall = match &boundary.response {
                                        Some(r) => r.velocity_at(pos),
                                        None => rapier_to_salva_vector(
                                            body.map_or(RapierVector::ZERO, |b| {
                                                b.velocity_at_point(point)
                                            }),
                                        ),
                                    };
                                    let relative = fluid.velocities[*particle_id] - wall;
                                    let inward = if proj.is_inside { *normal } else { -*normal };
                                    let closing = inward.dot(&relative);
                                    if proj.is_inside {
                                        fluid.positions[*particle_id] -=
                                            inward * (distance + margin);
                                    }
                                    if closing > 0.0
                                        && (proj.is_inside || closing * timestep.dt() >= distance)
                                    {
                                        let delta = -inward * closing;
                                        let change =
                                            boundary.response.as_ref().map_or(delta, |r| {
                                                r.exchange(
                                                    pos,
                                                    delta,
                                                    fluid.particle_mass(*particle_id),
                                                )
                                            });
                                        fluid.velocities[*particle_id] += change;
                                    }
                                }
                                boundary.positions.push(sample);
                                boundary.volumes.push(na::zero::<math::Real>());
                                coupling.features.push(feature);
                            }
                            HGridEntry::BoundaryParticle(..) => {
                                // Not yet implemented.
                            }
                        }
                    }
                }
            }

            boundary.clear_forces(true);
            true
        });

        // Impulses on a later collider also affect earlier samples on the same
        // body. Read velocities once, after all contact impulses have landed.
        for (handle, coupling) in &self.coupling.entries {
            let body = colliders[*handle].parent().and_then(|p| bodies.get(p));
            let boundary = &mut boundaries[coupling.boundary];
            boundary
                .velocities
                .extend(boundary.positions.iter().map(|pos| {
                    if let Some(r) = &boundary.response {
                        return r.velocity_at(*pos);
                    }
                    let v = body.map_or(RapierVector::ZERO, |b| {
                        b.velocity_at_point(salva_to_rapier_vector(*pos))
                    });
                    rapier_to_salva_vector(v)
                }));
        }
    }

    fn transmit_forces(
        &mut self,
        timestep: &TimestepManager,
        boundaries: &mut BoundarySet,
        force_coefficient: math::Real,
    ) {
        for (parent, response) in self.responses.drain(..) {
            let velocity = *response.velocity.read().unwrap();
            if self.bodies[parent].vels() != &velocity {
                self.bodies[parent].set_vels(velocity, true);
            }
        }
        for (collider, coupling) in &self.coupling.entries {
            if let (Some(collider), Some(boundary)) = (
                self.colliders.get(*collider),
                boundaries.get_mut(coupling.boundary),
            ) {
                boundary.response = None;
                if boundary.positions.is_empty() {
                    continue;
                }

                if let Some(forces) = &boundary.forces {
                    let forces = forces.read().unwrap();
                    if let Some(parent) = collider.parent() {
                        if let Some(body) = self.bodies.get_mut(parent) {
                            for (pos, force) in
                                boundary.positions.iter().zip(forces.iter().cloned())
                            {
                                if force == math::Vector::zeros() {
                                    continue;
                                }
                                body.apply_impulse_at_point(
                                    salva_to_rapier_vector(
                                        force * timestep.dt() * force_coefficient,
                                    ),
                                    salva_to_rapier_vector(*pos),
                                    true,
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "dim2"))]
mod tests {
    use super::*;
    use crate::object::{Boundary, Fluid};
    use rapier::prelude::*;

    #[test]
    fn removed_collider_leaves_no_boundary_in_the_grid() {
        let mut pipeline = FluidsPipeline::new(0.05, 2.0);
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let wall = colliders.insert(ColliderBuilder::ball(0.1));
        let world = &mut pipeline.liquid_world;
        let _ = world.add_fluid(Fluid::new(
            vec![math::Vector::new(0.15, 0.0)],
            0.05,
            1000.0,
            Default::default(),
        ));
        let boundary = world.add_boundary(Boundary::new(vec![], Default::default()));
        let _ = pipeline.coupling.register_coupling(
            boundary,
            wall,
            ColliderSampling::DynamicContactSampling,
        );
        pipeline.step(&RapierVector::ZERO, 0.01, &colliders, &mut bodies);
        assert!(pipeline.liquid_world.boundaries()[boundary].num_particles() > 0);
        let _ = colliders.remove(
            wall,
            &mut IslandManager::new(),
            &mut bodies,
            &mut SoftBodySet::new(),
            true,
        );
        let next = colliders.insert(ColliderBuilder::ball(0.1));
        assert_ne!(wall, next);
        pipeline.step(&RapierVector::ZERO, 0.01, &colliders, &mut bodies);
        assert_eq!(pipeline.liquid_world.boundaries().len(), 0);
        assert!(pipeline.coupling.entries.is_empty());
    }

    #[test]
    fn static_velocity_uses_the_world_point_on_the_rotating_parent() {
        let mut pipeline = FluidsPipeline::new(0.05, 2.0);
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let body = bodies.insert(
            RigidBodyBuilder::kinematic_velocity_based()
                .translation(RapierVector::new(4.0, -3.0))
                .angvel(2.0),
        );
        let wall = colliders.insert_with_parent(
            ColliderBuilder::ball(0.5)
                .density(0.0)
                .translation(RapierVector::new(0.25, 0.0)),
            body,
            &mut bodies,
        );
        let boundary = pipeline
            .liquid_world
            .add_boundary(Boundary::new(vec![], Default::default()));
        let _ = pipeline.coupling.register_coupling(
            boundary,
            wall,
            ColliderSampling::StaticSampling(vec![math::Vector::new(0.5, 0.0)]),
        );
        pipeline.step(&RapierVector::ZERO, 0.01, &colliders, &mut bodies);
        let samples = &pipeline.liquid_world.boundaries()[boundary];
        assert_eq!(samples.positions[0], math::Vector::new(4.75, -3.0));
        assert_eq!(
            samples.velocities[0],
            rapier_to_salva_vector(bodies[body].velocity_at_point(RapierVector::new(4.75, -3.0)))
        );
    }

    #[test]
    fn uniform_motion_adds_no_pressure_or_penetration_correction() {
        for dynamic in [false, true] {
            let mut pipeline = FluidsPipeline::new(0.025, 2.0);
            let mut bodies = RigidBodySet::new();
            let mut colliders = ColliderSet::new();
            let body = bodies.insert(
                RigidBodyBuilder::kinematic_velocity_based().linvel(RapierVector::new(0.0, -4.0)),
            );
            let wall = colliders.insert_with_parent(
                ColliderBuilder::cuboid(0.5, 0.05).translation(RapierVector::new(0.0, -0.05)),
                body,
                &mut bodies,
            );
            let boundary = pipeline
                .liquid_world
                .add_boundary(Boundary::new(vec![], Default::default()));
            let sampling = if dynamic {
                ColliderSampling::DynamicContactSampling
            } else {
                ColliderSampling::StaticSampling(
                    (-6..=6)
                        .map(|x| math::Vector::new(x as math::Real * 0.05, 0.05))
                        .collect(),
                )
            };
            let _ = pipeline
                .coupling
                .register_coupling(boundary, wall, sampling);
            let dt = 1.0 / 120.0;
            pipeline.step(&RapierVector::ZERO, dt, &colliders, &mut bodies);
            let positions = if dynamic {
                vec![math::Vector::new(0.0, 0.031)]
            } else {
                (0..33)
                    .map(|i| {
                        math::Vector::new(
                            (i % 11 - 5) as math::Real * 0.05,
                            (i / 11 + 1) as math::Real * 0.05,
                        )
                    })
                    .collect()
            };
            let mut fluid = Fluid::new(positions, 0.025, 1000.0, Default::default());
            let v = math::Vector::new(0.0, -4.0);
            fluid.velocities.fill(v);
            let handle = pipeline.liquid_world.add_fluid(fluid);
            pipeline.step(&RapierVector::ZERO, dt, &colliders, &mut bodies);
            assert!(pipeline.liquid_world.fluids()[handle]
                .velocities
                .iter()
                .all(|vel| *vel == v));
        }
    }

    #[test]
    fn first_step_conserves_momentum_without_accelerating_a_light_wall_past_the_particle() {
        for (density, x, y, viscous) in [
            (1.0, 0.0, 0.031, false),
            (1000.0, 0.0, 0.031, false),
            (1.0, 0.23, 0.031, false),
            (1.0, 0.23, 0.031, true),
            (1.0, 0.0, 0.026, false),
            (1.0, 0.0, 0.04, false),
        ] {
            let mut pipeline = FluidsPipeline::new(0.025, 2.0);
            let mut bodies = RigidBodySet::new();
            let mut colliders = ColliderSet::new();
            let body = bodies.insert(RigidBodyBuilder::dynamic());
            let wall = colliders.insert_with_parent(
                ColliderBuilder::cuboid(0.5, 0.05)
                    .density(density)
                    .translation(RapierVector::new(0.0, -0.05)),
                body,
                &mut bodies,
            );
            let boundary = pipeline
                .liquid_world
                .add_boundary(Boundary::new(vec![], Default::default()));
            let _ = pipeline.coupling.register_coupling(
                boundary,
                wall,
                ColliderSampling::DynamicContactSampling,
            );
            let mut fluid = Fluid::new(
                vec![math::Vector::new(x, y)],
                0.025,
                1000.0,
                Default::default(),
            );
            fluid.velocities[0] = math::Vector::new(4.0, -4.0);
            if viscous {
                fluid
                    .nonpressure_forces
                    .push(Box::new(crate::solver::XSPHViscosity::new(0.5, 1.0)));
            }
            let mass = fluid.particle_mass(0);
            let handle = pipeline.liquid_world.add_fluid(fluid);
            pipeline.step(&RapierVector::ZERO, 1.0 / 120.0, &colliders, &mut bodies);
            let impulse = bodies[body].mass() * bodies[body].linvel().y;
            let received = mass * (pipeline.liquid_world.fluids()[handle].velocities[0].y + 4.0);
            assert!(received > 0.0);
            assert!((received + impulse).abs() < 0.00001);
            let wall = &bodies[body];
            let v = pipeline.liquid_world.fluids()[handle].velocities[0];
            if y == 0.031 && !viscous {
                assert!((v.y - wall.velocity_at_point(RapierVector::new(x, y)).y).abs() < 0.00001);
            }
            let tangent = (v.x - 4.0) * mass;
            assert!((tangent + wall.linvel().x * wall.mass()).abs() < 0.00001);
            let spin = wall.angvel() * wall.mass_properties().effective_angular_inertia();
            assert!((x * received - (y + 0.05) * tangent + spin).abs() < 0.00001);
            assert!(wall.kinetic_energy() + mass * v.norm_squared() / 2.0 <= mass * 16.0);
        }
    }

    #[test]
    fn a_particle_inside_a_thin_wall_returns_to_the_near_face() {
        let mut pipeline = FluidsPipeline::new(0.011, 2.0);
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let wall = colliders
            .insert(ColliderBuilder::cuboid(0.5, 0.05).translation(RapierVector::new(0.0, -0.05)));
        let boundary = pipeline
            .liquid_world
            .add_boundary(Boundary::new(vec![], Default::default()));
        let _ = pipeline.coupling.register_coupling(
            boundary,
            wall,
            ColliderSampling::DynamicContactSampling,
        );
        let mut fluid = Fluid::new(
            vec![math::Vector::new(0.0, -0.0256)],
            0.011,
            1000.0,
            Default::default(),
        );
        fluid.velocities[0].y = -6.322;
        let handle = pipeline.liquid_world.add_fluid(fluid);
        pipeline.step(&RapierVector::ZERO, 1.0 / 240.0, &colliders, &mut bodies);
        assert!(pipeline.liquid_world.fluids()[handle].positions[0].y >= 0.0);
    }
}
