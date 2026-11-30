// 从 Gazebo 物理引擎读取 link 原点的真值；不从指令或位置差分伪造速度/加速度。
#include <memory>
#include <string>

#include <gz/common/Console.hh>
#include <gz/msgs/Utility.hh>
#include <gz/msgs/odometry.pb.h>
#include <gz/msgs/vector3d.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/transport/Node.hh>
#include <sdf/Element.hh>

namespace microfly
{
class GroundTruth final : public gz::sim::System,
                          public gz::sim::ISystemConfigure,
                          public gz::sim::ISystemPostUpdate
{
  public: void Configure(const gz::sim::Entity &_entity,
                         const std::shared_ptr<const sdf::Element> &_sdf,
                         gz::sim::EntityComponentManager &_ecm,
                         gz::sim::EventManager &) override
  {
    for (const auto *key : {"body_frame", "odometry_topic", "acceleration_topic"})
    {
      if (!_sdf->HasElement(key))
      {
        gzerr << "MicroFly GroundTruth requires explicit " << key << '\n';
        return;
      }
    }
    this->bodyFrame = _sdf->Get<std::string>("body_frame");
    const auto entities = gz::sim::entitiesFromScopedName(this->bodyFrame, _ecm, _entity);
    if (entities.size() != 1)
    {
      gzerr << "MicroFly body_frame must identify exactly one link\n";
      return;
    }
    this->link = gz::sim::Link(*entities.begin());
    if (!this->link.Valid(_ecm))
    {
      gzerr << "MicroFly body_frame does not identify a link\n";
      return;
    }
    this->link.EnableVelocityChecks(_ecm);
    this->link.EnableAccelerationChecks(_ecm);
    this->odometry = this->node.Advertise<gz::msgs::Odometry>(_sdf->Get<std::string>("odometry_topic"));
    this->acceleration = this->node.Advertise<gz::msgs::Vector3d>(_sdf->Get<std::string>("acceleration_topic"));
    this->ready = this->odometry && this->acceleration;
  }

  public: void PostUpdate(const gz::sim::UpdateInfo &_info,
                          const gz::sim::EntityComponentManager &_ecm) override
  {
    if (!this->ready || _info.paused)
      return;
    const auto pose = this->link.WorldPose(_ecm);
    const auto velocity = this->link.WorldLinearVelocity(_ecm);
    const auto angular = this->link.WorldAngularVelocity(_ecm);
    const auto linearAcceleration = this->link.WorldLinearAcceleration(_ecm);
    if (!pose || !velocity || !angular || !linearAcceleration)
    {
      if (!this->missingReported)
        gzerr << "MicroFly is waiting for physics pose, velocity and acceleration components\n";
      this->missingReported = true;
      return;
    }
    this->missingReported = false;
    gz::msgs::Odometry odom;
    gz::msgs::Vector3d accel;
    gz::msgs::Set(odom.mutable_header()->mutable_stamp(), _info.simTime);
    gz::msgs::Set(accel.mutable_header()->mutable_stamp(), _info.simTime);
    for (auto *header : {odom.mutable_header(), accel.mutable_header()})
    {
      auto *frame = header->add_data();
      frame->set_key("frame_id");
      frame->add_value("world_enu");
      auto *child = header->add_data();
      child->set_key("child_frame_id");
      child->add_value(this->bodyFrame);
      auto *source = header->add_data();
      source->set_key("source");
      source->add_value("microfly_gazebo_ground_truth_v1");
    }
    gz::msgs::Set(odom.mutable_pose(), *pose);
    // 遵循里程计约定：pose 在世界系，twist 在 child/body FLU 系。
    gz::msgs::Set(odom.mutable_twist()->mutable_linear(), pose->Rot().RotateVectorReverse(*velocity));
    gz::msgs::Set(odom.mutable_twist()->mutable_angular(), pose->Rot().RotateVectorReverse(*angular));
    // 此值为世界系运动学加速度，悬停时为零，不是 IMU 比力；不能再次减重力。
    gz::msgs::Set(&accel, *linearAcceleration);
    this->odometry.Publish(odom);
    this->acceleration.Publish(accel);
  }

  private: gz::sim::Link link;
  private: gz::transport::Node node;
  private: gz::transport::Node::Publisher odometry;
  private: gz::transport::Node::Publisher acceleration;
  private: std::string bodyFrame;
  private: bool ready{false};
  private: bool missingReported{false};
};
}

GZ_ADD_PLUGIN(microfly::GroundTruth, gz::sim::System,
              microfly::GroundTruth::ISystemConfigure,
              microfly::GroundTruth::ISystemPostUpdate)
GZ_ADD_PLUGIN_ALIAS(microfly::GroundTruth, "microfly::GroundTruth")
