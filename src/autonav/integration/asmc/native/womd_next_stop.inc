// WOMD explicitly identifies the controlled lane, including mid-lane controls.
// Node equality alone can associate a signal with another lane at a junction.
if(current_it->second.womd_segment_adjacency) {
  bool found=false;double best=max_distance;
  for(const auto& stop:stop_lines_) {
    if(!stop.valid || stop.womd_controlled_link_id.empty())continue;
    double distance=0;
    if(findForwardDistance(current_link_id,current_link_s,stop.womd_controlled_link_id,
        stop.womd_controlled_link_s,max_distance,&distance) && distance>=0 && distance<=best) {
      best=distance;*out_stop_line=stop;found=true;
    }
  }
  if(found)*out_distance=best;
  return found;
}
