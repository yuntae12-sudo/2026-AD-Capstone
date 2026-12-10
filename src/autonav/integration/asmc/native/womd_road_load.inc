// Included only inside the original AvoidRoadMap::Load after YAML parsing.
// The original K-City branch below this insertion remains byte-for-byte intact.
if(product["schema_version"].as<std::string>("")=="autonav.womd_road/v1") {
  const auto map_id=product["map_id"].as<std::string>();
  product_sha256_=product["product_sha256"].as<std::string>();
  if(product["frame_id"].as<std::string>()!="map" || map_id.rfind("womd:",0)!=0 ||
     markings["schema_version"].as<std::string>()!="autonav.womd_road/v1" ||
     markings["frame_id"].as<std::string>()!="map" || markings["map_id"].as<std::string>()!=map_id)
    throw std::runtime_error("WOMD road frame/identity mismatch");
  autonav_asmc::verify_product(areas,product_sha256_);
  if(autonav_asmc::sha256(autonav_asmc::bytes(lines))!=product["lines_sha256"].as<std::string>())
    throw std::runtime_error("WOMD marking bytes mismatch");
  const auto grid_path=areas.substr(0,areas.find_last_of("/\\")+1)+"drivable_grid.rle";
  const auto grid_bytes=autonav_asmc::bytes(grid_path);
  const auto newline=grid_bytes.find('\n');
  if(newline==std::string::npos)throw std::runtime_error("missing WOMD raster header");
  const auto grid_hash=product["grid"]["sha256"].as<std::string>();
  if(grid_bytes.substr(0,newline)!="# asmc.drivable_grid/v1 "+product_sha256_+" "+grid_hash ||
     autonav_asmc::sha256(grid_bytes.substr(newline+1))!=grid_hash)
    throw std::runtime_error("WOMD raster bytes mismatch");
  std::istringstream input(grid_bytes.substr(newline+1));
  if(!(input>>grid_width_>>grid_height_>>grid_resolution_>>grid_x_>>grid_y_) ||
     grid_width_<=0||grid_height_<=0||grid_resolution_!=.2||
     grid_width_!=product["grid"]["width"].as<int>() || grid_height_!=product["grid"]["height"].as<int>() ||
     grid_x_!=product["grid"]["origin_x"].as<double>() || grid_y_!=product["grid"]["origin_y"].as<double>())
    throw std::runtime_error("WOMD raster metadata mismatch");
  grid_rows_.assign(grid_height_,{});
  int row,begin,end,previous_row=-1,previous_end=-1;
  std::size_t count=0;
  while(input>>row>>begin>>end) {
    if(row<0||row>=grid_height_||begin<0||end>grid_width_||begin>=end ||
       row<previous_row||(row==previous_row&&begin<=previous_end))
      throw std::runtime_error("invalid or overlapping WOMD raster run");
    grid_rows_[row].push_back({begin,end});count+=end-begin;
    previous_row=row;previous_end=end;
  }
  if(!input.eof()||count==0||count!=product["grid"]["covered_cells"].as<std::size_t>())
    throw std::runtime_error("incomplete WOMD raster");
  // Footprint/overlap/recovery checks use raster cells, not these vector rings.
  // Hole interiors remain absent from the verified raster.
  for(const auto& area:product["drivable_areas"]) {
    Polygon p{{},INFINITY,INFINITY,-INFINITY,-INFINITY};
    for(const auto& c:area["polygon"]) {
      Point point{c[0].as<double>(),c[1].as<double>()};
      if(!std::isfinite(point.x+point.y))throw std::runtime_error("invalid WOMD polygon");
      p.points.push_back(point);p.xmin=std::min(p.xmin,point.x);p.ymin=std::min(p.ymin,point.y);
      p.xmax=std::max(p.xmax,point.x);p.ymax=std::max(p.ymax,point.y);
    }
    if(p.points.size()<3)throw std::runtime_error("empty WOMD polygon");
    areas_.push_back(std::move(p));
  }
  for(const auto& feature:markings["features"]) {
    const auto attributes=feature["attributes"];
    if(attributes["pattern"].as<std::string>()!="solid")continue;
    const auto coordinates=feature["geometry"]["coordinates"];
    const double half_width=attributes["line_width_m"].as<double>()/2;
    if(!std::isfinite(half_width)||half_width<0)throw std::runtime_error("invalid paint width");
    for(std::size_t i=1;i<coordinates.size();++i) {
      const Point a{coordinates[i-1][0].as<double>(),coordinates[i-1][1].as<double>()};
      const Point b{coordinates[i][0].as<double>(),coordinates[i][1].as<double>()};
      if(!std::isfinite(a.x+a.y+b.x+b.y))throw std::runtime_error("invalid paint point");
      protected_lines_.push_back({a,b,std::min(a.x,b.x)-half_width,std::min(a.y,b.y)-half_width,
          std::max(a.x,b.x)+half_width,std::max(a.y,b.y)+half_width,half_width,true});
    }
  }
  for(std::size_t i=0;i<protected_lines_.size();++i) {
    const auto& line=protected_lines_[i];
    for(int x=int(std::floor(line.xmin/10));x<=int(std::floor(line.xmax/10));++x)
      for(int y=int(std::floor(line.ymin/10));y<=int(std::floor(line.ymax/10));++y)
        line_bins_[BinKey(x,y)].push_back(i);
  }
  enabled_=true;return true;
}
