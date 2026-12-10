#pragma once
// In-process evaluation transport. No ROS node, spinner or background timer.
// Original messages, ROS time, callbacks and planning algorithms are retained.
#include <ros/time.h>
#include <ros/duration.h>
#include <boost/shared_ptr.hpp>
#include <yaml-cpp/yaml.h>
#include <any>
#include <cstdio>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <XmlRpcValue.h>

#define ROS_ERROR(...) do { std::fprintf(stderr,__VA_ARGS__); std::fputc('\n',stderr); } while(0)
#define ROS_WARN(...) ROS_ERROR(__VA_ARGS__)
#define ROS_INFO(...) ROS_ERROR(__VA_ARGS__)
#define ROS_DEBUG(...) do {} while(0)
#define ROS_ERROR_STREAM(x) do { std::cerr << x << '\n'; } while(0)
#define ROS_WARN_STREAM(x) ROS_ERROR_STREAM(x)
#define ROS_INFO_STREAM(x) ROS_ERROR_STREAM(x)
#define ROS_DEBUG_STREAM(x) do {} while(0)
#define ROS_WARN_THROTTLE(t,...) ROS_ERROR(__VA_ARGS__)
#define ROS_ERROR_THROTTLE(t,...) ROS_ERROR(__VA_ARGS__)
#define ROS_INFO_THROTTLE(t,...) ROS_ERROR(__VA_ARGS__)
#define ROS_WARN_STREAM_THROTTLE(t,x) ROS_ERROR_STREAM(x)
#define ROS_INFO_STREAM_THROTTLE(t,x) ROS_ERROR_STREAM(x)
#define ROS_INFO_ONCE(...) do { static bool emitted=false; if(!emitted){emitted=true;ROS_INFO(__VA_ARGS__);} } while(0)

namespace ros {
struct SteadyTimerEvent {};
struct SteadyTimer { void stop() {} };
struct Subscriber { void shutdown() {} };
struct EvaluationBus {
  YAML::Node parameters;
  std::map<std::string,std::any> published;
  std::map<std::string,unsigned long> publication_count;
};
class Publisher {
  std::shared_ptr<EvaluationBus> bus_;
  std::string topic_;
 public:
  Publisher()=default;
  Publisher(std::shared_ptr<EvaluationBus> b,std::string t):bus_(std::move(b)),topic_(std::move(t)){}
  template<class M> void publish(const M& message) const {
    if(!bus_) throw std::runtime_error("unbound evaluation publisher");
    bus_->published[topic_]=message;
    ++bus_->publication_count[topic_];
  }
  unsigned int getNumSubscribers() const { return 1; }
  explicit operator bool() const {return bool(bus_);}
};
template<class M> class MessageEvent {
  boost::shared_ptr<M> message_;
 public:
  explicit MessageEvent(boost::shared_ptr<M> m):message_(std::move(m)){}
  boost::shared_ptr<M> getConstMessage() const {return message_;}
  boost::shared_ptr<M> getMessage() const {return message_;}
  std::string getPublisherName() const {return "autonav_evaluation_input";}
};
namespace this_node { inline std::string getName(){return "autonav_evaluation_native";} }
inline void spin(){throw std::logic_error("evaluation transport requires explicit scheduling");}
class NodeHandle {
  std::shared_ptr<EvaluationBus> bus_;
 public:
  explicit NodeHandle(std::shared_ptr<EvaluationBus> b):bus_(std::move(b)){}
  template<class T> void param(const std::string& key,T& result,const T& fallback) const {
    const YAML::Node value=static_cast<const YAML::Node&>(bus_->parameters)[key];
    result=value?value.as<T>():fallback;
  }
  template<class T> T param(const std::string& key,const T& fallback) const {
    T result;param(key,result,fallback);return result;
  }
  bool hasParam(const std::string& key) const {
    return bool(static_cast<const YAML::Node&>(bus_->parameters)[key]);
  }
  template<class T> bool getParam(const std::string& key,T& out) const {
    if(!hasParam(key))return false;
    out=static_cast<const YAML::Node&>(bus_->parameters)[key].as<T>();return true;
  }
  bool getParam(const std::string& key,XmlRpc::XmlRpcValue& out) const {
    if(!hasParam(key))return false;
    const auto node=static_cast<const YAML::Node&>(bus_->parameters)[key];
    // BehaviorInput's only XML-RPC parameter is the numeric per-link cap map.
    // Reject other shapes instead of silently replacing them with defaults.
    if(!node.IsMap())return false;
    for(const auto item:node) {
      try {out[item.first.as<std::string>()]=item.second.as<double>();}
      catch(const YAML::Exception&){return false;}
    }
    return true;
  }
  template<class M> Publisher advertise(const std::string& topic,int) const {return {bus_,topic};}
  template<class M,class F> Subscriber subscribe(const std::string&,int,F) const {return {};}
  template<class C,class F> Subscriber subscribe(const std::string&,int,F,C*) const {return {};}
  template<class C,class F> SteadyTimer createSteadyTimer(const WallDuration&,F,C*) const {return {};}
};
}
