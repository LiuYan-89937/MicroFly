// 回合边界重置机体，不回退世界时钟，也不销毁传感器和渲染上下文。
#include <mutex>
#include <optional>
#include <vector>

#include <gz/msgs/Utility.hh>
#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/pose.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/components/AngularVelocityCmd.hh>
#include <gz/sim/components/JointAxis.hh>
#include <gz/sim/components/JointVelocityReset.hh>
#include <gz/sim/components/LinearVelocityCmd.hh>
#include <gz/transport/Node.hh>

namespace microfly
{
class EpisodeReset final : public gz::sim::System,
                           public gz::sim::ISystemConfigure,
                           public gz::sim::ISystemPreUpdate
{
  public: void Configure(const gz::sim::Entity &_entity,
      const std::shared_ptr<const sdf::Element> &,
      gz::sim::EntityComponentManager &_ecm, gz::sim::EventManager &) override
  {
    this->model = gz::sim::Model(_entity);
    this->node.Advertise("/model/" + this->model.Name(_ecm) + "/reset",
                        &EpisodeReset::Request, this);
  }

  public: bool Request(const gz::msgs::Pose &_request, gz::msgs::Boolean &_response)
  {
    std::lock_guard<std::mutex> guard(this->mutex);
    this->pending = gz::msgs::Convert(_request);
    _response.set_data(true);
    return true;
  }

  public: void PreUpdate(const gz::sim::UpdateInfo &_info,
                        gz::sim::EntityComponentManager &_ecm) override
  {
    if (_info.paused)
      return;
    // Link 的速度命令会持续覆盖动力学。重置只作用于一个物理步，随后交回电机和重力。
    for (const auto entity : this->resetLinks)
    {
      _ecm.RemoveComponent<gz::sim::components::LinearVelocityCmd>(entity);
      _ecm.RemoveComponent<gz::sim::components::AngularVelocityCmd>(entity);
    }
    this->resetLinks.clear();
    std::optional<gz::math::Pose3d> pose;
    {
      std::lock_guard<std::mutex> guard(this->mutex);
      pose.swap(this->pending);
    }
    if (!pose)
      return;
    this->model.SetWorldPoseCmd(_ecm, *pose);
    for (const auto entity : _ecm.Descendants(this->model.Entity()))
    {
      gz::sim::Link link(entity);
      if (link.Valid(_ecm))
      {
        link.SetLinearVelocity(_ecm, gz::math::Vector3d::Zero);
        link.SetAngularVelocity(_ecm, gz::math::Vector3d::Zero);
        this->resetLinks.push_back(entity);
      }
      // 清除旋翼关节速度，避免把上回合的转动动量带入下一次起飞。
      if (_ecm.Component<gz::sim::components::JointAxis>(entity))
      {
        const auto axes = _ecm.Component<gz::sim::components::JointAxis2>(entity) ? 2 : 1;
        _ecm.SetComponentData<gz::sim::components::JointVelocityReset>(
            entity, std::vector<double>(axes, 0.));
      }
    }
  }

  private: gz::sim::Model model;
  private: gz::transport::Node node;
  private: std::mutex mutex;
  private: std::optional<gz::math::Pose3d> pending;
  private: std::vector<gz::sim::Entity> resetLinks;
};
}

GZ_ADD_PLUGIN(microfly::EpisodeReset, gz::sim::System,
              microfly::EpisodeReset::ISystemConfigure,
              microfly::EpisodeReset::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(microfly::EpisodeReset, "microfly::EpisodeReset")
