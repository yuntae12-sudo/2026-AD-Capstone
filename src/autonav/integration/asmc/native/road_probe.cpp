#include "Frenet/Map/AvoidRoadMap.hpp"
#include <string>
thread_local std::string last_error;
extern "C" void* road_create(const char* folder) {
  auto* map=new AvoidRoadMap;
  if(!map->Load(std::string(folder)+"/drivable.json",std::string(folder)+"/lines.json",last_error)) {
    delete map;return nullptr;
  }
  return map;
}
extern "C" const char* road_error(){return last_error.c_str();}
extern "C" int road_footprint(void* handle,double x,double y,double yaw,double length,double width) {
  if(!handle)return -1;
  VehicleShape body;body.length=length;body.width=width;body.rear_overhang=length/2;body.road_outer_width=width;
  return static_cast<AvoidRoadMap*>(handle)->FootprintInside(x,y,yaw,body);
}
extern "C" void road_destroy(void* handle){delete static_cast<AvoidRoadMap*>(handle);}
