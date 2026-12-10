// Access only transport boundaries; original lifecycle/fallback stays in RunV2.
public:
  void evaluationInputs(const asmc_msgs::VehicleState& vehicle,
                        const planning_inputs::DetectedObjectArray& objects) {
    vehicleCallback(asmc_msgs::VehicleState::ConstPtr(new asmc_msgs::VehicleState(vehicle)));
    objectsCallback(planning_inputs::DetectedObjectArray::ConstPtr(new planning_inputs::DetectedObjectArray(objects)));
  }
  bool evaluationCycle(const ros::Time& now) { return runV2PlanningCycle(now); }
  bool evaluationReady() const { return runtime_loaded_ && planner_initialized_; }
  FrenetPlanner& evaluationPlanner() { return planner_; }
private:
