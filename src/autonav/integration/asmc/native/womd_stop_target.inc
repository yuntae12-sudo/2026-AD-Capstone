  const auto womd_stop=feature.extra_flags.find("womd_road_stop");
  if(context.hard.planned_stop && womd_stop!=feature.extra_flags.end() && womd_stop->second) {
    const double target=feature.extra_values.at("womd_stop_target_s");
    const double existing=feature.dynamic.action==DynamicAction::STOP?
        std::min(feature.dynamic.stop_s,feature.signal.stop_target_s):feature.signal.stop_target_s;
    if(!context.target.has_stop_target || target<=existing) {
      context.target.has_stop_target=context.target.has_target_pose=true;
      context.target.stop_x=context.target.target_x=feature.extra_values.at("womd_stop_x");
      context.target.stop_y=context.target.target_y=feature.extra_values.at("womd_stop_y");
      context.target.target_yaw=feature.extra_values.at("womd_stop_yaw");
    }
  }
