#include "Behavior/Map/mgeo_loader.hpp"
#include "Behavior/Map/route_manager.hpp"
#include "lane_segment_input.hpp"
#include <yaml-cpp/yaml.h>
#include <stdexcept>
thread_local std::string lane_result;
extern "C" const char* lane_probe(const char* request) {
  try {
    const auto input=YAML::Load(request);behavior_planner::MGeoLoader map;
    if(!map.load(input["links"].as<std::string>(),input["nodes"].as<std::string>()))throw std::runtime_error("map load failed");
    behavior_planner::RouteManager route;
    if(!route.initialize(map,input["route"].as<std::vector<std::string>>()))throw std::runtime_error("route load failed");
    behavior_planner::LinkInfo link;
    if(!map.getLink(input["lane"].as<std::string>(),&link))throw std::runtime_error("lane missing");
    autonav_asmc::select_lane_segment(link,input["station"].as<double>());
    YAML::Node result;result["left_target"]=link.left_dst_link_id;result["right_target"]=link.right_dst_link_id;
    result["left_allowed"]=link.can_move_left;result["right_allowed"]=link.can_move_right;
    behavior_planner::StopLineInfo stop;double distance=0;
    result["has_stop"]=route.findNextSignalizedStopLine(0.,1000.,&stop,&distance);
    if(stop.valid){result["stop_lane"]=stop.womd_controlled_link_id;result["stop_id"]=stop.traffic_light_id;result["stop_s"]=distance;}
    for(const auto* key:{"left_target","right_target","stop_lane","stop_id"})
      if(result[key])result[key].SetTag("tag:yaml.org,2002:str");
    lane_result=YAML::Dump(result);return lane_result.c_str();
  }catch(const std::exception& e){YAML::Node result;result["error"]=e.what();lane_result=YAML::Dump(result);return lane_result.c_str();}
}
