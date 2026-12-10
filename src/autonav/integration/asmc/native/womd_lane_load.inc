if(link_root["schema_version"].as<std::string>("")=="autonav.womd_lanes/v1") {
  link.womd_segment_adjacency=true;
  auto read=[&](const char* key,auto& target) {
    for(const auto n:value[key]) {
      WomdNeighborSegment segment;
      segment.start_s=n["start_s"].as<double>();segment.end_s=n["end_s"].as<double>();
      segment.target=n["target"].as<std::string>();segment.crossable=n["crossable"].as<bool>();
      if(!std::isfinite(segment.start_s+segment.end_s)||segment.start_s<0||
         segment.end_s<segment.start_s||segment.target.empty())throw std::runtime_error("invalid WOMD adjacency interval");
      target.push_back(segment);
    }
  };
  read("womd_left_neighbors",link.womd_left_neighbors);
  read("womd_right_neighbors",link.womd_right_neighbors);
}
