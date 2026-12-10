#pragma once
#include "asmc_geometry/motion_evidence.hpp"
#include <cmath>
#include <string>
#include <stdexcept>

namespace autonav_asmc {
// Input conversion reuses the pinned ASMC history on world-frame observations.
// Ego compensation is zero because these coordinates are already in map frame.
class ObservedMotion {
  asmc_geometry::motion_evidence::MotionHistory history_;
 public:
  template<class Object> unsigned classify(Object& object,double stamp) {
    using namespace asmc_geometry::motion_evidence;
    std::vector<Point> hull;
    for(const auto& p:object.obb_corners)hull.push_back({p.x,p.y});
    const auto motion=history_.update("womd_map",object.id,stamp,
        {object.center.x,object.center.y},0.,0.,true,nullptr,&hull);
    // Keep measured current velocity intact for native prediction. Motion
    // semantics require observed displacement, never the semantic class alone.
    if(!motion.valid)return 0;
    if(motion.stationary)return 1;
    return std::hypot(motion.velocity.x,motion.velocity.y)>=.2?3:0;
  }
};

struct RoadStop {
  bool active=false;
  double line_s=0,target_s=0,distance=0,x=0,y=0,yaw=0;
  template<class Route> RoadStop on_route(const Route& route) const {
    RoadStop mapped=*this;
    if(active) {
      double lateral=0.;std::string link;
      if(!route.projectEgo(x,y,&mapped.target_s,&lateral,&link))
        throw std::invalid_argument("WOMD stop cannot be projected onto native behavior route");
    }
    return mapped;
  }
  template<class Feature> void apply(Feature& feature) const {
    feature.extra_flags["womd_road_stop"]=active;
    if(!active)return;
    auto& v=feature.extra_values;
    v["womd_stop_line_s"]=line_s;v["womd_stop_target_s"]=target_s;
    v["womd_stop_distance"]=distance;
    v["womd_stop_x"]=x;v["womd_stop_y"]=y;v["womd_stop_yaw"]=yaw;
  }
};
}
