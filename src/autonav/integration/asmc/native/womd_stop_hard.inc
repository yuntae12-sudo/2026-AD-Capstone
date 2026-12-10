  // Explicit WOMD control constraint: never disguise a stop sign as RED.
  const auto womd_stop=feature.extra_flags.find("womd_road_stop");
  if(womd_stop!=feature.extra_flags.end() && womd_stop->second &&
     feature.extra_values.at("womd_stop_distance")<=stop_detection_distance) {
    const double target=feature.extra_values.at("womd_stop_target_s");
    hard.stop_before_s=hard.planned_stop?std::min(hard.stop_before_s,target):target;
    hard.planned_stop=true;
    result+="womd_road_control;";
  }
