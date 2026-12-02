"""A Drake simulation of a box on a table in a vertical plane, moved by spherical fingers that track
commanded positions.

The world frame W has x horizontal and z up, and the plane of motion is y = 0. The table top is at
z = 0. The box is a 3D box whose cross-section in the plane is the problem's rectangle. A planar
joint keeps it in the plane, with coordinates (x, z, θ), where θ turns x towards z. Each finger is a
sphere of the problem's radius, centered in the plane, on two prismatic joints along x and z. A PD
controller in the plant drives each joint to its commanded position and velocity, and a commanded
force in W is added to the joint forces. Gravity does not act on the fingers.

Contact is hydroelastic: the box is compliant, and the table and the fingers are rigid. Every
geometry has the same friction coefficient μ, so that every contact has the coefficient μ.
"""

from dataclasses import dataclass, field
from typing import Callable, NamedTuple, Protocol

import numpy as np
import numpy.typing as npt
from pydrake.geometry import (
    AddCompliantHydroelasticProperties,
    AddContactMaterial,
    AddRigidHydroelasticProperties,
    Box,
    Meshcat,
    MeshcatVisualizer,
    MeshcatVisualizerParams,
    ProximityProperties,
    Role,
    Sphere,
)
from pydrake.math import RigidTransform, RotationMatrix
from pydrake.multibody.plant import (
    AddMultibodyPlantSceneGraph,
    ContactModel,
    CoulombFriction,
    DiscreteContactApproximation,
    MultibodyPlant,
)
from pydrake.multibody.tree import (
    FixedOffsetFrame,
    PdControllerGains,
    PlanarJoint,
    PrismaticJoint,
    SpatialInertia,
)
from pydrake.systems.analysis import Simulator
from pydrake.systems.framework import BasicVector, Context, DiagramBuilder, LeafSystem
from pydrake.systems.primitives import LogVectorOutput

from planning_through_contact.planning.planar.vertical_plane_manipulation import (
    VerticalPlaneProblem,
)

TABLE_SIZE = np.array([2.0, 0.5, 0.1])
LOG_PERIOD = 0.01


@dataclass(frozen=True)
class SimulationParameters:
    """The time step of the discrete plant, the fingers' PD gains (N/m and N s/m) and mass, the
    box's extent along y, and the box's hydroelastic modulus (Pa) and Hunt-Crossley dissipation
    (s/m)."""

    time_step: float
    finger_position_gain: float
    finger_velocity_gain: float
    finger_mass: float
    object_depth: float
    hydroelastic_modulus: float
    hunt_crossley_dissipation: float


@dataclass(frozen=True)
class Disturbance:
    """Differences between the simulation and the planning model.

    friction_scale multiplies every friction coefficient, so every contact's coefficient is scaled
    by it. mass_scale multiplies the box's mass and rotational inertia. finger_position_offset, in
    W, is added to every commanded finger position. push_force, in W, acts on the box's center of
    mass from push_start_time for push_duration seconds.
    """

    friction_scale: float = 1.0
    mass_scale: float = 1.0
    finger_position_offset: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(2))
    push_force: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(2))
    push_start_time: float = 0.0
    push_duration: float = 0.0


class FingerCommand(Protocol):
    def evaluate(
        self, t: float
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Returns the fingers' commanded positions, velocities and forces in W at time t, each of
        shape (number of fingers, 2)."""
        ...


class SimulationState(NamedTuple):
    """The time, the box's pose (x, z, θ) and the fingers' positions in W, one row per finger."""

    time: float
    object_pose: npt.NDArray[np.float64]
    finger_positions: npt.NDArray[np.float64]


class SimulationLog(NamedTuple):
    """The box's poses (x, z, θ) and the fingers' positions in W at times, every LOG_PERIOD."""

    times: npt.NDArray[np.float64]
    object_poses: npt.NDArray[np.float64]
    finger_positions: npt.NDArray[np.float64]


class VerticalPlaneSimulation:
    """The simulation of the module docstring, with a finger command that can be replaced while it
    runs."""

    def __init__(
        self,
        problem: VerticalPlaneProblem,
        parameters: SimulationParameters,
        disturbance: Disturbance,
        initial_pose: npt.NDArray[np.float64],
        initial_finger_positions: npt.NDArray[np.float64],
        meshcat: Meshcat | None,
    ):
        """initial_pose is (x, z, θ), and initial_finger_positions holds one row per finger, in W."""
        if problem.table_friction_coeff != problem.finger_object_friction_coeff:
            raise ValueError(
                "The simulation gives every geometry one friction coefficient, so it needs the "
                "table's and the fingers' friction coefficients to be equal."
            )
        builder = DiagramBuilder()
        plant, scene_graph = AddMultibodyPlantSceneGraph(builder, parameters.time_step)
        plant.set_discrete_contact_approximation(DiscreteContactApproximation.kSap)
        plant.set_contact_model(ContactModel.kHydroelasticWithFallback)
        friction = CoulombFriction(
            problem.table_friction_coeff * disturbance.friction_scale,
            problem.table_friction_coeff * disturbance.friction_scale,
        )
        _add_table(plant, friction)
        self._box_joint = _add_box(plant, problem, parameters, disturbance, friction)
        self._finger_joints = [
            _add_finger(plant, problem, parameters, friction, j) for j in range(problem.num_fingers)
        ]
        plant.Finalize()

        self._command_source = builder.AddSystem(
            _FingerCommandSource(problem.num_fingers, disturbance.finger_position_offset)
        )
        for j, (x_joint, _) in enumerate(self._finger_joints):
            instance = x_joint.model_instance()
            builder.Connect(
                self._command_source.desired_state_ports[j],
                plant.get_desired_state_input_port(instance),
            )
            builder.Connect(
                self._command_source.actuation_ports[j], plant.get_actuation_input_port(instance)
            )
        push = builder.AddSystem(
            _PushSource(plant.num_velocities(), self._box_joint.velocity_start(), disturbance)
        )
        builder.Connect(push.get_output_port(), plant.get_applied_generalized_force_input_port())
        self._logger = LogVectorOutput(plant.get_state_output_port(), builder, LOG_PERIOD)
        self._visualizer = None
        if meshcat is not None:
            meshcat.Delete()
            meshcat.SetCameraPose(np.array([0.1, -1.0, 0.15]), np.array([0.1, 0.0, 0.1]))
            self._visualizer = MeshcatVisualizer.AddToBuilder(
                builder, scene_graph, meshcat, MeshcatVisualizerParams(role=Role.kIllustration)
            )
        self._plant = plant
        self._diagram = builder.Build()
        self._simulator = Simulator(self._diagram)
        context = self._simulator.get_mutable_context()
        plant_context = plant.GetMyMutableContextFromRoot(context)
        self._box_joint.set_pose(plant_context, initial_pose[:2], initial_pose[2])
        for (x_joint, z_joint), position in zip(self._finger_joints, initial_finger_positions):
            x_joint.set_translation(plant_context, position[0])
            z_joint.set_translation(plant_context, position[1])
        if self._visualizer is not None:
            self._visualizer.StartRecording()
        self._simulator.Initialize()

    def state(self) -> SimulationState:
        context = self._simulator.get_context()
        plant_context = self._plant.GetMyContextFromRoot(context)
        p = self._box_joint.get_translation(plant_context)
        theta = self._box_joint.get_rotation(plant_context)
        fingers = np.array(
            [
                [x_joint.get_translation(plant_context), z_joint.get_translation(plant_context)]
                for x_joint, z_joint in self._finger_joints
            ]
        )
        return SimulationState(context.get_time(), np.array([p[0], p[1], theta]), fingers)

    def set_finger_command(self, command: FingerCommand) -> None:
        self._command_source.command = command

    def advance_to(self, t: float) -> None:
        self._simulator.AdvanceTo(t)

    def publish_recording(self) -> None:
        """Ends the Meshcat recording and publishes it, so that Meshcat.StaticHtml holds it."""
        if self._visualizer is None:
            raise ValueError("The simulation has no Meshcat. Pass a Meshcat to record.")
        self._visualizer.StopRecording()
        self._visualizer.PublishRecording()

    def log(self) -> SimulationLog:
        log = self._logger.FindLog(self._simulator.get_context())
        plant_context = self._plant.CreateDefaultContext()
        poses, fingers = [], []
        for x in log.data().T:
            self._plant.SetPositionsAndVelocities(plant_context, x)
            p = self._box_joint.get_translation(plant_context)
            poses.append([p[0], p[1], self._box_joint.get_rotation(plant_context)])
            fingers.append(
                [
                    [xj.get_translation(plant_context), zj.get_translation(plant_context)]
                    for xj, zj in self._finger_joints
                ]
            )
        return SimulationLog(log.sample_times(), np.array(poses), np.array(fingers))


def run_controller(
    simulation: VerticalPlaneSimulation,
    controller: Callable[[SimulationState], FingerCommand | None],
    control_period: float,
    duration: float,
) -> None:
    """Simulates until duration, calling controller with the simulation's state every
    control_period seconds from time 0. A returned command replaces the current one, and None keeps
    it."""
    for t in np.arange(0.0, duration, control_period):
        command = controller(simulation.state())
        if command is not None:
            simulation.set_finger_command(command)
        simulation.advance_to(min(t + control_period, duration))


def _add_table(plant: MultibodyPlant, friction: CoulombFriction) -> None:
    """Adds the table as a box welded to the world, with its top face at z = 0."""
    X_WT = RigidTransform([0.0, 0.0, -TABLE_SIZE[2] / 2])
    properties = ProximityProperties()
    AddRigidHydroelasticProperties(0.05, properties)
    AddContactMaterial(friction=friction, properties=properties)
    shape = Box(*TABLE_SIZE)
    world = plant.world_body()
    plant.RegisterCollisionGeometry(world, X_WT, shape, "table", properties)
    plant.RegisterVisualGeometry(world, X_WT, shape, "table", np.array([0.6, 0.6, 0.6, 1.0]))


def _add_box(
    plant: MultibodyPlant,
    problem: VerticalPlaneProblem,
    parameters: SimulationParameters,
    disturbance: Disturbance,
    friction: CoulombFriction,
) -> PlanarJoint:
    """Adds the box on a planar joint in the plane y = 0 and returns the joint.

    The joint's frame F on the world has the axes (x, z, −y) of W, so that the joint's coordinates
    are (x, z, θ). The frame M on the box has the same rotation in the box's frame, so that the
    box's frame is W at θ = 0.
    """
    vertices = problem.object_vertices
    width, height = vertices.max(axis=0) - vertices.min(axis=0)
    is_centered_rectangle = len(vertices) == 4 and np.allclose(np.abs(vertices), [width / 2, height / 2])
    if not is_centered_rectangle:
        raise ValueError("The simulation supports only a rectangle centered at its center of mass.")
    instance = plant.AddModelInstance("box")
    mass = problem.mass * disturbance.mass_scale
    body = plant.AddRigidBody(
        "box",
        instance,
        SpatialInertia.SolidBoxWithMass(mass, width, parameters.object_depth, height),
    )
    shape = Box(width, parameters.object_depth, height)
    properties = ProximityProperties()
    AddCompliantHydroelasticProperties(0.01, parameters.hydroelastic_modulus, properties)
    AddContactMaterial(
        dissipation=parameters.hunt_crossley_dissipation, friction=friction, properties=properties
    )
    plant.RegisterCollisionGeometry(body, RigidTransform(), shape, "box", properties)
    plant.RegisterVisualGeometry(body, RigidTransform(), shape, "box", np.array([0.2, 0.4, 0.8, 1.0]))
    X_F = RigidTransform(RotationMatrix.MakeXRotation(np.pi / 2))
    frame_on_world = plant.AddFrame(FixedOffsetFrame("box_plane", plant.world_frame(), X_F))
    frame_on_box = plant.AddFrame(FixedOffsetFrame("box_joint_frame", body.body_frame(), X_F))
    return plant.AddJoint(PlanarJoint("box_planar_joint", frame_on_world, frame_on_box))


def _add_finger(
    plant: MultibodyPlant,
    problem: VerticalPlaneProblem,
    parameters: SimulationParameters,
    friction: CoulombFriction,
    j: int,
) -> tuple[PrismaticJoint, PrismaticJoint]:
    """Adds finger j as a sphere on prismatic joints along x and z with PD-controlled actuators, and
    returns the two joints."""
    instance = plant.AddModelInstance(f"finger_{j}")
    carriage = plant.AddRigidBody(
        f"finger_{j}_carriage", instance, SpatialInertia.SolidSphereWithMass(1e-3, 0.01)
    )
    radius = problem.finger_radius
    body = plant.AddRigidBody(
        f"finger_{j}", instance, SpatialInertia.SolidSphereWithMass(parameters.finger_mass, radius)
    )
    properties = ProximityProperties()
    AddRigidHydroelasticProperties(radius / 4, properties)
    AddContactMaterial(friction=friction, properties=properties)
    plant.RegisterCollisionGeometry(body, RigidTransform(), Sphere(radius), f"finger_{j}", properties)
    color = [np.array([0.9, 0.5, 0.1, 1.0]), np.array([0.2, 0.7, 0.3, 1.0])][j % 2]
    plant.RegisterVisualGeometry(body, RigidTransform(), Sphere(radius), f"finger_{j}", color)
    x_joint = plant.AddJoint(
        PrismaticJoint(f"finger_{j}_x", plant.world_frame(), carriage.body_frame(), [1, 0, 0])
    )
    z_joint = plant.AddJoint(
        PrismaticJoint(f"finger_{j}_z", carriage.body_frame(), body.body_frame(), [0, 0, 1])
    )
    gains = PdControllerGains(p=parameters.finger_position_gain, d=parameters.finger_velocity_gain)
    for joint in (x_joint, z_joint):
        actuator = plant.AddJointActuator(joint.name(), joint)
        actuator.set_controller_gains(gains)
    plant.mutable_gravity_field().set_enabled(instance, False)
    return x_joint, z_joint


class _FingerCommandSource(LeafSystem):
    """Outputs, per finger, the desired state (x, z, ẋ, ż) and the commanded force of the current
    FingerCommand, with finger_position_offset added to the positions."""

    def __init__(self, num_fingers: int, finger_position_offset: npt.NDArray[np.float64]):
        super().__init__()
        self.command: FingerCommand | None = None
        self._offset = np.asarray(finger_position_offset)
        self.desired_state_ports = [
            self.DeclareVectorOutputPort(
                f"finger_{j}_desired_state", 4, lambda c, out, j=j: self._desired_state(c, out, j)
            )
            for j in range(num_fingers)
        ]
        self.actuation_ports = [
            self.DeclareVectorOutputPort(
                f"finger_{j}_actuation", 2, lambda c, out, j=j: self._actuation(c, out, j)
            )
            for j in range(num_fingers)
        ]

    def _evaluate(self, context: Context):
        if self.command is None:
            raise ValueError("No finger command is set. Call set_finger_command before simulating.")
        return self.command.evaluate(context.get_time())

    def _desired_state(self, context: Context, output: BasicVector, j: int) -> None:
        positions, velocities, _ = self._evaluate(context)
        output.SetFromVector(np.concatenate([positions[j] + self._offset, velocities[j]]))

    def _actuation(self, context: Context, output: BasicVector, j: int) -> None:
        _, _, forces = self._evaluate(context)
        output.SetFromVector(forces[j])


class _PushSource(LeafSystem):
    """Outputs the generalized forces of the push of a Disturbance on the box's planar joint, whose
    velocities start at box_velocity_start and are (ẋ, ż, θ̇) with generalized forces (f_x, f_z, τ)."""

    def __init__(self, num_velocities: int, box_velocity_start: int, disturbance: Disturbance):
        super().__init__()
        self._num_velocities = num_velocities
        self._start = box_velocity_start
        self._disturbance = disturbance
        self.DeclareVectorOutputPort("generalized_force", num_velocities, self._calc)

    def _calc(self, context: Context, output: BasicVector) -> None:
        d = self._disturbance
        force = np.zeros(self._num_velocities)
        if d.push_start_time <= context.get_time() < d.push_start_time + d.push_duration:
            force[self._start : self._start + 2] = d.push_force
        output.SetFromVector(force)
