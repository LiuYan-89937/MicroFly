#!/bin/sh
. ${R}etc/init.d/rc.mc_defaults
PX4_SIMULATOR=gz
PX4_SIM_MODEL=fastlab_micro_d430
param set-default MC_ROLLRATE_K 0.25
param set-default MC_PITCHRATE_K 0.25
param set-default MC_YAWRATE_K 0.5
param set-default MPC_USE_HTE 0
param set-default THR_MDL_FAC 1.0
param set-default EKF2_EV_CTRL 13
param set-default EKF2_GPS_CTRL 0
param set-default EKF2_HGT_REF 0
param set-default EKF2_EV_DELAY 0.0
param set-default CA_AIRFRAME 0
param set-default CA_ROTOR_COUNT 4
# Uniform rotor-effectiveness scaling for the normalized PX4 allocator.
# With CT=6.5, |CT*KM|=0.0325 is below its 0.05 weak-axis threshold,
# which removes yaw control. CT=100 preserves all active axes within the
# documented parameter range; Gazebo thrust/moment coefficients are unchanged.
param set-default CA_ROTOR0_CT 100.0
param set-default CA_ROTOR1_CT 100.0
param set-default CA_ROTOR2_CT 100.0
param set-default CA_ROTOR3_CT 100.0
param set-default SIM_GZ_EN 1
param set-default MPC_THR_HOVER 0.4166666666666667
param set-default CA_ROTOR0_PX 0.03958140680020561
param set-default CA_ROTOR0_PY 0.040305086527633205
param set-default CA_ROTOR0_PZ 0.04419352640545146
param set-default CA_ROTOR0_KM 0.005
param set-default SIM_GZ_EC_FUNC1 101
param set-default SIM_GZ_EC_MIN1 0
param set-default SIM_GZ_EC_MAX1 3000.0
param set-default CA_ROTOR1_PX -0.0410287662550608
param set-default CA_ROTOR1_PY -0.040305086527633205
param set-default CA_ROTOR1_PZ 0.04419352640545146
param set-default CA_ROTOR1_KM 0.005
param set-default SIM_GZ_EC_FUNC2 102
param set-default SIM_GZ_EC_MIN2 0
param set-default SIM_GZ_EC_MAX2 3000.0
param set-default CA_ROTOR2_PX 0.03958140680020561
param set-default CA_ROTOR2_PY -0.040305086527633205
param set-default CA_ROTOR2_PZ 0.04419352640545146
param set-default CA_ROTOR2_KM -0.005
param set-default SIM_GZ_EC_FUNC3 103
param set-default SIM_GZ_EC_MIN3 0
param set-default SIM_GZ_EC_MAX3 3000.0
param set-default CA_ROTOR3_PX -0.0410287662550608
param set-default CA_ROTOR3_PY 0.040305086527633205
param set-default CA_ROTOR3_PZ 0.04419352640545146
param set-default CA_ROTOR3_KM -0.005
param set-default SIM_GZ_EC_FUNC4 104
param set-default SIM_GZ_EC_MIN4 0
param set-default SIM_GZ_EC_MAX4 3000.0
param set-default SIM_GZ_EN_GPS 0
param set-default EKF2_BARO_NOISE 0.144
