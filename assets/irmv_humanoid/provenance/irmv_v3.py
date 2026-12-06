import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from irmv_humanoid_locomotion.assets import ASSET_DIR

# armature 电机转子、齿轮折算到关节轴上的惯性
ARMATURE_8520 = 0.125579552
ARMATURE_6020 = 0.0358060596
# Hz单位转换到rad/s
NATURAL_FREQ = 10 * 2.0 * math.pi  # 10 Hz
# 阻尼比
DAMPING_RATIO = 2.0
# Kp = J × ωn²
STIFFNESS_8520 = ARMATURE_8520 * NATURAL_FREQ**2
STIFFNESS_6020 = ARMATURE_6020 * NATURAL_FREQ**2
# Kd = 2ζJωn
DAMPING_8520 = 2.0 * DAMPING_RATIO * ARMATURE_8520 * NATURAL_FREQ
DAMPING_6020 = 2.0 * DAMPING_RATIO * ARMATURE_6020 * NATURAL_FREQ

# STIFFNESS_8520 ≈ 495.79, STIFFNESS_6020 ≈ 141.36
# DAMPING_8520   ≈ 31.56,  DAMPING_6020   ≈ 9.00
# 两者比值均等于 armature 惯量比 ≈ 3.507

IRMV_V3_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        # base可以移动
        fix_base=False,
        replace_cylinders_with_capsules=False,
        asset_path=f"{ASSET_DIR}/irmv_v3_description/urdf/irmv_v3.urdf",
        # 接触传感器
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            # 重力开启
            disable_gravity=False,
            # 不将黎保留加速度，每步重置
            retain_accelerations=False,
            # 无线性阻尼，无角阻尼
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.75),
        joint_pos={
            ".*_hip_pitch_joint": -0.3,
            ".*_knee_joint": 0.6,
            ".*_ankle_pitch_joint": -0.3,
        },
        joint_vel={".*": 0.0},
    ),
    # 关节位置限制缩小到定义的90%
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],
            effort_limit_sim=50.0,
            velocity_limit_sim=30.0,
            stiffness={
                ".*_hip_yaw_joint": 70.0,
                ".*_hip_roll_joint": 80.0,
                ".*_hip_pitch_joint": 80.0,
                ".*_knee_joint": 70.0,
            },
            damping={
                ".*_hip_yaw_joint": 2.0,
                ".*_hip_roll_joint": 3.0,
                ".*_hip_pitch_joint": 3.0,
                ".*_knee_joint": 0.5,
            },
            armature=ARMATURE_8520,
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit_sim=50.0,
            velocity_limit_sim=30.0,
            stiffness=40.0,
            damping=1.0,
            armature=2.0 * ARMATURE_6020,
        ),
    },
)
