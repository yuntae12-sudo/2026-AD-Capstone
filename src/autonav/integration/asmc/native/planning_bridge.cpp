#include "Planning/PlanningPort.hpp"
#include "Execution/RequestedIntent.hpp"
#include "Parser/BehaviorInput.hpp"
#include "womd_behavior.hpp"
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <unordered_map>

namespace {
thread_local std::string last_error;
double finite(const YAML::Node& n,const char* key) {
  const double v=n[key].as<double>();
  if(!std::isfinite(v))throw std::invalid_argument(std::string("nonfinite ")+key);
  return v;
}
ros::Time time(double value) {
  if(!std::isfinite(value)||value<=0||value>=4294967296.)throw std::invalid_argument("positive ROS simulation time required");
  ros::Time result;result.fromSec(value);return result;
}
struct ObservedSignals : behavior_planner::TrafficLightProvider {
  std::unordered_map<std::string,behavior_planner::TrafficLightState> states;
  std::unordered_map<std::string,bool> recent;
  behavior_planner::TrafficLightState getState(const std::string& id,
      behavior_planner::SignalMovement) const override {
    const auto it=states.find(id);
    return it==states.end()?behavior_planner::TrafficLightState::UNKNOWN:it->second;
  }
  bool hasRecentDetection(const std::string& id) const override {
    const auto it=recent.find(id);return it!=recent.end()&&it->second;
  }
  std::string getRawLabel() const override {return "WOMD_OBSERVED_LANE_STATE";}
};
struct Runtime {
  std::shared_ptr<ros::EvaluationBus> bus=std::make_shared<ros::EvaluationBus>();
  std::unique_ptr<frenet_planner_ros::PlanningPort> port;
  std::unique_ptr<behavior_planner::BehaviorInput> behavior;
  std::shared_ptr<ObservedSignals> signals=std::make_shared<ObservedSignals>();
  asmc_msgs::BehaviorCommand last_command;
  int selected_behavior=-1;
  std::string trajectory_topic,feedback_topic,output;
  double last_time=0;
  autonav_asmc::ObservedMotion motion;
  Runtime(const YAML::Node& config) {
    const std::string file=config["planner_configuration"].as<std::string>();
    bus->parameters["planner/config_path"]=file;
    // Explicitly supplied parameters preserve all original absent defaults.
    if(config["parameters"]) for(const auto item:config["parameters"])
      bus->parameters[item.first.as<std::string>()]=item.second;
    if(config["behavior_parameters"]) for(const auto item:config["behavior_parameters"])
      bus->parameters[item.first.as<std::string>()]=item.second;
    if(config["behavior_parameters"] &&
        bus->parameters["signal_policy/mode"].as<std::string>("shadow")=="active")
      throw std::runtime_error("camera-verified active signal policy has no WOMD camera evidence adapter");
    const auto original=YAML::LoadFile(file);
    trajectory_topic=original["runtime"]["publish_topics"]["trajectory"].as<std::string>();
    feedback_topic=original["runtime"]["publish_topics"]["feedback_v2"].as<std::string>();
    ros::Time::init();ros::Time::setNow(time(1.));
    port=std::make_unique<frenet_planner_ros::PlanningPort>(ros::NodeHandle(bus),ros::NodeHandle(bus),
        [this](const asmc_msgs::FrenetFeedback& f){if(behavior)behavior->receiveFeedback(f);});
    if(!port->evaluationReady())throw std::runtime_error("original planning runtime initialization failed");
    const auto body=port->evaluationPlanner().vehicle_shape();
    if(std::abs(body.rear_overhang-body.length/2)>1e-8 ||
       std::abs(port->evaluationPlanner().rear_overhang()-body.length/2)>1e-8)
      throw std::runtime_error("BOX_CENTER geometry required");
    if(config["behavior_parameters"]) {
      port->useNativeControlInput();
      behavior=std::make_unique<behavior_planner::BehaviorInput>(ros::NodeHandle(bus),ros::NodeHandle(bus),
          [this](const asmc_planner::RequestedIntent& request){
            last_command=request.command;selected_behavior=int(request.decision.selected_behavior);
            port->receiveIntent(request);
          },port->dynamicEnvironment());
      if(!behavior->evaluationReady())throw std::runtime_error("native behavior map/route/v2 initialization failed");
      behavior->evaluationTraffic(signals);
      behavior->setHighwayRoute(port->highwayRoute());
      behavior->setHighwayReferenceSource([this]{return port->highwayReferenceStatus();});
    }
  }
  const char* step(const YAML::Node& n) {
    const double now=finite(n,"now");const auto stamp=time(now);
    if(now<=last_time)throw std::invalid_argument("cycle time must increase");
    asmc_msgs::VehicleState vehicle;planning_inputs::DetectedObjectArray objects;
    asmc_msgs::BehaviorCommand command;
    const bool has_input=bool(n["observation"]),has_command=bool(n["command"]);
    if(has_command && behavior)throw std::invalid_argument("forced commands cannot accompany native behavior policy");
    ObservedSignals incoming_signals;
    autonav_asmc::RoadStop incoming_stop;
    if(has_input) {
      const auto input=n["observation"],e=input["ego"];
      if(e["reference_point"].as<std::string>()!="BOX_CENTER")throw std::invalid_argument("reference point");
      vehicle.header.frame_id="map";vehicle.header.stamp=time(finite(e,"stamp"));
      vehicle.valid=e["valid"].as<bool>();vehicle.source=asmc_msgs::VehicleState::SOURCE_UNKNOWN;
      vehicle.x=finite(e,"x");vehicle.y=finite(e,"y");vehicle.yaw=finite(e,"yaw");
      vehicle.speed=finite(e,"speed");vehicle.acceleration=finite(e,"acceleration");
      vehicle.yaw_rate=finite(e,"curvature")*vehicle.speed;
      objects.header.frame_id="map";objects.header.stamp=time(finite(input,"source_stamp"));
      if(objects.header.stamp!=vehicle.header.stamp || objects.header.stamp>stamp)
        throw std::invalid_argument("inconsistent observation time");
      for(const auto v:input["objects"]) {
        planning_inputs::DetectedObject o;
        o.id=v["id"].as<int>();o.type=v["type"].as<unsigned>();
        o.motion_state=v["motion_state"].as<unsigned>();o.classification=v["classification"].as<std::string>();
        o.camera_class="unknown";o.velocity_unavailable=v["velocity_unavailable"].as<bool>();
        o.center.x=finite(v,"x");o.center.y=finite(v,"y");o.yaw=finite(v,"yaw");
        o.vx=finite(v,"vx");o.vy=finite(v,"vy");o.length=finite(v,"length");o.width=finite(v,"width");
        if(v["corners"].size()!=8)throw std::invalid_argument("eight corners required");
        double low=INFINITY,high=-INFINITY;
        for(unsigned i=0;i<8;++i){const auto p=v["corners"][i];auto& q=o.obb_corners[i];
          q.x=p[0].as<double>();q.y=p[1].as<double>();q.z=p[2].as<double>();
          if(!std::isfinite(q.x+q.y+q.z))throw std::invalid_argument("invalid corner");
          low=std::min(low,q.z);high=std::max(high,q.z);
        }
        o.center.z=(low+high)/2;o.height=high-low;objects.objects.push_back(o);
      }
      if(behavior) for(const auto s:input["signals"]) {
        const auto id=s["traffic_light_id"].as<std::string>();const auto state=s["state"].as<int>();
        if(state<0||state>3||incoming_signals.states.count(id))throw std::invalid_argument("invalid signal snapshot");
        incoming_signals.states[id]=static_cast<behavior_planner::TrafficLightState>(state);
        incoming_signals.recent[id]=s["received_current"].as<bool>();
      }
      if(input["road_controls"])for(const auto control:input["road_controls"]["controls"]) {
        const double target=finite(control,"target_s");
        if(incoming_stop.active && target>=incoming_stop.target_s)continue;
        incoming_stop.active=true;incoming_stop.target_s=target;
        incoming_stop.line_s=finite(control,"line_s");
        incoming_stop.distance=finite(control,"distance_to_line");
        incoming_stop.x=control["command_xy"][0].as<double>();
        incoming_stop.y=control["command_xy"][1].as<double>();
        incoming_stop.yaw=finite(control,"command_yaw");
        if(!std::isfinite(incoming_stop.x+incoming_stop.y))throw std::invalid_argument("invalid road stop pose");
      }
    }
    if(has_command) {
      const auto c=n["command"];
      command.header.frame_id=c["frame"].as<std::string>("map");command.header.stamp=time(finite(c,"stamp"));
      command.command_id=c["command_id"].as<unsigned>();command.maneuver_type=c["maneuver"].as<unsigned>();
      command.execution_request=c["request"].as<unsigned>(0);command.direction=c["direction"].as<unsigned>(0);
      command.merge_type=c["merge_type"].as<unsigned>(0);command.valid_until=time(finite(c,"valid_until"));
      command.desired_speed_mps=finite(c,"desired_speed");
      command.primary_object_id=c["primary_object_id"].as<int>(-1);
      command.preferred_front_object_id=c["preferred_front_object_id"].as<int>(-1);
      command.preferred_rear_object_id=c["preferred_rear_object_id"].as<int>(-1);
      command.source_link_id=c["source_link"].as<std::string>("");command.target_link_id=c["target_link"].as<std::string>("");
      command.use_custom_follow_gap=c["custom_gap"].as<bool>(false);
      command.desired_time_gap_s=c["time_gap"].as<double>(-1.);command.minimum_gap_m=c["minimum_gap"].as<double>(-1.);
      command.has_target_pose=c["has_target_pose"].as<bool>(false);
      if(command.has_target_pose) {
        const auto p=c["target_pose"];if(p.size()!=7)throw std::invalid_argument("target pose needs seven fields");
        auto& v=command.target_pose_map.position;auto& q=command.target_pose_map.orientation;
        v.x=p[0].as<double>();v.y=p[1].as<double>();v.z=p[2].as<double>();
        q.x=p[3].as<double>();q.y=p[4].as<double>();q.z=p[5].as<double>();q.w=p[6].as<double>();
      }
    }
    // Parse the entire input before advancing the original runtime.
    ros::Time::setNow(stamp);
    bus->published.clear();
    if(has_input) {
      for(auto& object:objects.objects)
        object.motion_state=motion.classify(object,objects.header.stamp.toSec());
      port->evaluationInputs(vehicle,objects);
      if(behavior) {
        *signals=std::move(incoming_signals);
        behavior->evaluationRoadStop(incoming_stop);
        behavior->evaluationInputs(vehicle,objects);
        behavior->evaluationCycle();
      }
    }
    if(has_command)port->receiveIntent({behavior_planner::BehaviorContextData{},command});
    const bool handled=port->evaluationCycle(stamp);last_time=now;
    YAML::Node out;out["scope"]=behavior?"NATIVE_BEHAVIOR_AND_PLANNING_RUNTIME":"NATIVE_PLANNING_RUNTIME_NOT_BEHAVIOR_POLICY";
    if(behavior) {
      auto c=out["command"];c["behavior"]=selected_behavior;c["command_id"]=last_command.command_id;
      c["maneuver"]=int(last_command.maneuver_type);c["request"]=int(last_command.execution_request);
      c["primary_object_id"]=last_command.primary_object_id;c["reason"]=last_command.reason;
      c["desired_speed"]=last_command.desired_speed_mps;
      c["source_link"]=last_command.source_link_id;c["target_link"]=last_command.target_link_id;
      c["merge_type"]=int(last_command.merge_type);c["direction"]=int(last_command.direction);
      c["has_target_pose"]=bool(last_command.has_target_pose);
      c["target_x"]=last_command.target_pose_map.position.x;c["target_y"]=last_command.target_pose_map.position.y;
    }
    if(has_input) {
      auto counts=out["observed_motion_counts"];
      for(const auto& object:objects.objects) {
        const auto key=std::to_string(object.motion_state);counts[key]=counts[key].as<int>(0)+1;
      }
      out["womd_stop_active"]=incoming_stop.active;
    }
    out["handled"]=handled;out["now"]=now;out["steady_time"]=ros::SteadyTime::now().toSec();
    if(bus->published.count(trajectory_topic)) {
      const auto& t=std::any_cast<const asmc_msgs::Trajectory&>(bus->published.at(trajectory_topic));
      auto v=out["trajectory"];v["valid"]=bool(t.valid);v["failure_reason"]=int(t.failure_reason);
      v["execution_policy"]=int(t.execution_policy);v["stamp"]=t.header.stamp.toSec();v["dt"]=t.dt;
      v["points"]=YAML::Node(YAML::NodeType::Sequence);
      for(const auto& p:t.points){YAML::Node row;for(double x:{p.x,p.y,p.yaw,p.curvature,p.velocity,p.acceleration})row.push_back(x);v["points"].push_back(row);}
    }
    if(bus->published.count(feedback_topic)) {
      const auto& f=std::any_cast<const asmc_msgs::FrenetFeedback&>(bus->published.at(feedback_topic));
      auto v=out["feedback"];v["command_id"]=f.command_id;v["command_accepted"]=bool(f.command_accepted);
      v["execution_state"]=int(f.execution_state);v["result_code"]=int(f.result_code);
      v["trajectory_source"]=int(f.trajectory_source);v["plan_valid"]=bool(f.plan_valid);
    }
    YAML::Emitter emitter;emitter<<out;output=emitter.c_str();return output.c_str();
  }
};
}
extern "C" const char* planning_error(){return last_error.c_str();}
extern "C" void* planning_create(const char* config) {
  try {return new Runtime(YAML::Load(config));}catch(const std::exception& e){last_error=e.what();return nullptr;}
}
extern "C" const char* planning_step(void* p,const char* input) {
  try {return static_cast<Runtime*>(p)->step(YAML::Load(input));}catch(const std::exception& e){last_error=e.what();return nullptr;}
}
extern "C" int planning_reference(void* p,double s,double* out) {
  try {auto& planner=static_cast<Runtime*>(p)->port->evaluationPlanner();
    CartesianState pose{};
    if(!planner.ReferencePoseAt(s,pose))throw std::runtime_error("reference query failed");
    out[0]=pose.x;out[1]=pose.y;out[2]=pose.yaw;out[3]=pose.kappa;return 0;
  }catch(const std::exception& e){last_error=e.what();return -1;}
}
extern "C" void planning_destroy(void* p){delete static_cast<Runtime*>(p);}
extern "C" const char* planning_reference_geometry(void* p) {
  try {
    auto& runtime=*static_cast<Runtime*>(p);
    const auto& ref=runtime.port->evaluationPlanner().reference();
    YAML::Node result;result["length"]=ref.length;result["closed_loop"]=ref.closed_loop;
    for(const auto& point:ref.points) {
      YAML::Node row;
      for(double v:{point.s,point.x,point.y,point.theta,point.kappa})row.push_back(v);
      result["points"].push_back(row);
    }
    YAML::Emitter emitter;emitter<<result;runtime.output=emitter.c_str();return runtime.output.c_str();
  }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
