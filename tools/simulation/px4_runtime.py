"""Prepare a simulation instance from the configured PX4 SITL installation."""
from pathlib import Path
import shutil

from tools.primitive_control.tracking import TrackingDesign


def prepare_runtime(config, root):
    if config.get('tracking') is not None and config.get('odometry_tracking') is not None:
        raise ValueError('PX4 跟踪增益实验与里程计外环只能选择一个。')
    build = Path(config['px4_build'])
    romfs = root / 'romfs'
    shutil.copytree(build / 'etc', romfs / 'etc')
    source = Path(config['airframe']).read_text()
    localization = config.get('localization_source', 'gps')
    if localization == 'gps':
        # The self-contained GPS SITL leaves estimator selection at PX4 defaults.
        excluded = ('param set-default EKF2_EV_CTRL ', 'param set-default EKF2_GPS_CTRL ',
                    'param set-default EKF2_HGT_REF ', 'param set-default EKF2_EV_DELAY ',
                    'param set-default SIM_GZ_EN_GPS ')
    elif localization in ('external_vision', 'gazebo_odometry', 'optical_flow'):
        # Preserve the vehicle's configured external-vision/GPS estimator settings.
        excluded = ()
    else:
        raise ValueError(f'Unsupported PX4 localization source: {localization}')
    airframe = '\n'.join(line for line in source.splitlines() if not line.startswith(excluded)) + '\n'
    if config.get('gps_horizontal_baro'):
        if localization != 'gps':
            raise ValueError('Horizontal GNSS aiding requires GPS localization.')
        # EKF2_GPS_CTRL bits 0 and 2 select horizontal position and 3D velocity.
        airframe += 'param set-default EKF2_GPS_CTRL 5\nparam set-default EKF2_HGT_REF 0\n'
    if localization in ('gazebo_odometry', 'optical_flow'):
        # These are independent SITL sensor configurations. In particular,
        # flow must never receive the simulator's absolute pose or GPS fixes.
        mocap = localization == 'gazebo_odometry'
        params = {'SIM_GZ_EN_GPS': 0, 'EKF2_GPS_CTRL': 0, 'EKF2_HGT_REF': 0,
                  'SIM_GZ_EN_ODOM': int(mocap), 'EKF2_EV_CTRL': 13 if mocap else 0,
                  'SIM_GZ_EN_FLOW': int(not mocap), 'EKF2_OF_CTRL': int(not mocap),
                  'SIM_GZ_EN_LIDAR': int(not mocap)}
        prefixes = tuple(f'param set-default {name} ' for name in params)
        airframe = '\n'.join(line for line in airframe.splitlines() if not line.startswith(prefixes)) + '\n'
        airframe += ''.join(f'param set-default {name} {value}\n' for name, value in params.items())
    elif localization == 'external_vision' or not config.get('publish_gazebo_odometry', True):
        # The Gazebo bridge otherwise publishes simulator odometry as another
        # vehicle_visual_odometry source, mixing truth with the real VINS input.
        airframe += 'param set-default SIM_GZ_EN_ODOM 0\n'
    if config.get('tracking') is not None:
        design=TrackingDesign(**config['tracking'])
        airframe+='\n'.join(f'param set-default {name} {value:.12g}'
                           for name,value in design.px4_parameters.items())+'\n'
    (romfs / 'etc/init.d-posix/airframes/4002_gz_x500_depth').write_text(airframe)
    return romfs
