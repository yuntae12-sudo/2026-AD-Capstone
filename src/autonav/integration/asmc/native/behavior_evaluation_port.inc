public:
  void evaluationRoadStop(const autonav_asmc::RoadStop& stop) { womd_road_stop_=stop.on_route(route_); }
  void evaluationInputs(const asmc_msgs::VehicleState& vehicle,
                        const planning_inputs::DetectedObjectArray& objects) {
    egoCallback(asmc_msgs::VehicleState::ConstPtr(new asmc_msgs::VehicleState(vehicle)));
    detectedObjectsCallback(planning_inputs::DetectedObjectArray::ConstPtr(new planning_inputs::DetectedObjectArray(objects)));
  }
  void evaluationTraffic(std::shared_ptr<TrafficLightProvider> lights) {
    lights_=std::move(lights);
  }
  void evaluationCycle() { runOnce(); }
  bool evaluationReady() const { return map_loaded_ && route_loaded_ && use_v2_interface_; }
private:
  autonav_asmc::RoadStop womd_road_stop_;
