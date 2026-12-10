#pragma once
#include "Behavior/Map/link_info.hpp"
namespace autonav_asmc {
inline void select_lane_segment(behavior_planner::LinkInfo& link,double station) {
  if(!link.womd_segment_adjacency)return;
  auto select=[&](const auto& neighbors,bool& allowed,std::string& target) {
    allowed=false;target.clear();unsigned matches=0;
    for(const auto& item:neighbors)if(station>=item.start_s &&
        (station<item.end_s || (station==link.link_length && station==item.end_s))) {
      ++matches;allowed=item.crossable;target=item.target;
    }
    if(matches!=1){allowed=false;target.clear();}
  };
  select(link.womd_left_neighbors,link.can_move_left,link.left_dst_link_id);
  select(link.womd_right_neighbors,link.can_move_right,link.right_dst_link_id);
}
}
