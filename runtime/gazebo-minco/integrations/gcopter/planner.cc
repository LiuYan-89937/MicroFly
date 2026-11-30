// GCOPTER/MINCO adapter with optional fixed-altitude knot constraints; no ROS dependency.
#include <gcopter/geo_utils.hpp>
#include <gcopter/gcopter.hpp>
#include <gcopter/firi.hpp>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>

namespace py = pybind11;
using MatrixX3 = Eigen::Matrix<double, Eigen::Dynamic, 3>;

// 原生几何接口的统一契约：无效平面不能进入交集检查或轨迹优化。
void require_valid_region(const Eigen::MatrixX4d &region, const std::string &source) {
    if (region.rows() == 0)
        throw std::runtime_error(source + ": empty corridor region");
    for (Eigen::Index i = 0; i < region.rows(); ++i) {
        const double normal_length = region.row(i).head<3>().norm();
        if (!region.row(i).allFinite() || !std::isfinite(normal_length) || normal_length <= 0.0)
            throw std::runtime_error(source + ": non-finite or zero-normal plane at row " + std::to_string(i));
    }
}

template<int Degree>
py::dict serialize(const Trajectory<Degree> &trajectory, double cost) {
    std::vector<MatrixX3> coefficients;
    std::vector<double> durations;
    for (int i = 0; i < trajectory.getPieceNum(); ++i) {
        coefficients.emplace_back(trajectory[i].normalizePosCoeffMat().rowwise().reverse().transpose());
        durations.push_back(trajectory[i].getDuration());
    }
    py::dict result;
    result["status"] = "optimized";
    result["coefficients"] = coefficients;
    result["durations_s"] = durations;
    result["objective"] = cost;
    return result;
}

py::dict optimize_boundary_impl(const Eigen::Matrix3d &initial, const Eigen::Matrix3d &terminal,
                  const std::vector<Eigen::MatrixX4d> &corridor,
                  const Eigen::VectorXd &bounds, const Eigen::VectorXd &weights,
                  const Eigen::VectorXd &physical, double time_weight,
                  double smoothing, int intervals, double relative_tolerance, bool horizontal) {
    if (!initial.allFinite() || !terminal.allFinite())
        throw std::invalid_argument("Boundary p/v/a must be finite");
    for (size_t i = 0; i < corridor.size(); ++i)
        require_valid_region(corridor[i], "GCOPTER input region " + std::to_string(i));
    gcopter::GCOPTER_PolytopeSFC planner;
    py::dict result;
    // 官方接口的三列分别为位置、物理速度和物理加速度。
    if (!planner.setup(time_weight, initial, terminal, corridor, INFINITY,
                       smoothing, intervals, bounds, weights, physical)) {
        result["status"] = "corridor_setup_failed";
        return result;
    }
    if (horizontal) planner.setFixedAltitude();
    Trajectory<5> trajectory;
    const double cost = planner.optimize(trajectory, relative_tolerance);
    if (!std::isfinite(cost) || trajectory.getPieceNum() == 0) {
        result["status"] = "optimization_failed";
        return result;
    }
    return serialize(trajectory, cost);
}

py::dict optimize_boundary(const Eigen::Matrix3d &initial, const Eigen::Matrix3d &terminal,
                  const std::vector<Eigen::MatrixX4d> &corridor,
                  const Eigen::VectorXd &bounds, const Eigen::VectorXd &weights,
                  const Eigen::VectorXd &physical, double time_weight,
                  double smoothing, int intervals, double relative_tolerance) {
    return optimize_boundary_impl(initial, terminal, corridor, bounds, weights, physical,
                                  time_weight, smoothing, intervals, relative_tolerance, false);
}

py::dict optimize_horizontal(const Eigen::Matrix3d &initial, const Eigen::Matrix3d &terminal,
                  const std::vector<Eigen::MatrixX4d> &corridor,
                  const Eigen::VectorXd &bounds, const Eigen::VectorXd &weights,
                  const Eigen::VectorXd &physical, double time_weight,
                  double smoothing, int intervals, double relative_tolerance) {
    return optimize_boundary_impl(initial, terminal, corridor, bounds, weights, physical,
                                  time_weight, smoothing, intervals, relative_tolerance, true);
}

py::dict optimize(const Eigen::Vector3d &start, const Eigen::Vector3d &goal,
                  const std::vector<Eigen::MatrixX4d> &corridor,
                  const Eigen::VectorXd &bounds, const Eigen::VectorXd &weights,
                  const Eigen::VectorXd &physical, double time_weight,
                  double smoothing, int intervals, double relative_tolerance) {
    Eigen::Matrix3d initial = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d terminal = Eigen::Matrix3d::Zero();
    initial.col(0) = start;
    terminal.col(0) = goal;
    return optimize_boundary(initial, terminal, corridor, bounds, weights, physical,
                             time_weight, smoothing, intervals, relative_tolerance);
}

// MINCO 原版最小 snap：固定空间途经点，起终点 p/v/a/jerk 边界连续。
py::dict minimum_snap(const MatrixX3 &points, const Eigen::VectorXd &durations) {
    Eigen::Matrix<double, 3, 4> initial = Eigen::Matrix<double, 3, 4>::Zero();
    auto terminal = initial;
    initial.col(0) = points.row(0).transpose();
    terminal.col(0) = points.bottomRows(1).transpose();
    minco::MINCO_S4NU minco;
    minco.setConditions(initial, terminal, durations.size());
    minco.setParameters(points.middleRows(1, points.rows() - 2).transpose(), durations);
    Trajectory<7> trajectory;
    minco.getTrajectory(trajectory);
    double energy;
    minco.getEnergy(energy);
    return serialize(trajectory, energy);
}

Eigen::MatrixX4d inflate_region(const Eigen::MatrixX4d &boundary,
                               const MatrixX3 &obstacle_points,
                               const Eigen::Vector3d &start, const Eigen::Vector3d &goal,
                               int iterations, double epsilon) {
    require_valid_region(boundary, "FIRI boundary");
    if (!obstacle_points.allFinite() || !start.allFinite() || !goal.allFinite())
        throw std::invalid_argument("FIRI obstacle points and seed must be finite");
    Eigen::MatrixX4d result;
    if (!firi::firi(boundary, obstacle_points.transpose(), start, goal, result, iterations, epsilon))
        throw std::runtime_error("FIRI seed lies outside its bounding region");
    require_valid_region(result, "FIRI output");
    return result;
}

py::dict evaluate_flatness(const MatrixX3 &velocity, const MatrixX3 &acceleration,
                  const MatrixX3 &jerk, double yaw, const Eigen::VectorXd &physical) {
    flatness::FlatnessMap map;
    map.reset(physical(0), physical(1), physical(2), physical(3), physical(4), physical(5));
    Eigen::VectorXd thrust(velocity.rows());
    Eigen::MatrixX4d quaternion(velocity.rows(), 4);
    MatrixX3 rates(velocity.rows(), 3);
    for (int i = 0; i < velocity.rows(); ++i) {
        Eigen::Vector4d q;
        Eigen::Vector3d w;
        double f;
        map.forward(velocity.row(i).transpose(), acceleration.row(i).transpose(),
                    jerk.row(i).transpose(), yaw, 0.0, f, q, w);
        thrust(i) = f;
        quaternion.row(i) = q.transpose();
        rates.row(i) = w.transpose();
    }
    py::dict result;
    result["thrust_n"] = thrust;
    result["quaternion_wxyz"] = quaternion;
    result["bodyrate_radps"] = rates;
    return result;
}

PYBIND11_MODULE(microfly_gcopter_native, module) {
    module.attr("source_commit") = MICROFLY_GCOPTER_COMMIT;
    module.def("optimize", &optimize);
    module.def("optimize_boundary", &optimize_boundary);
    module.def("optimize_horizontal", &optimize_horizontal);
    module.def("flatness", &evaluate_flatness);
    module.def("minimum_snap", &minimum_snap);
    module.def("inflate_region", &inflate_region);
    module.def("regions_overlap", [](const Eigen::MatrixX4d &a, const Eigen::MatrixX4d &b, double epsilon) {
        require_valid_region(a, "Overlap first region");
        require_valid_region(b, "Overlap second region");
        return geo_utils::overlap(a, b, epsilon);
    });
}
