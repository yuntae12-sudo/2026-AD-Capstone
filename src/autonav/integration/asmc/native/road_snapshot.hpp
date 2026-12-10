#pragma once
#include <openssl/sha.h>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace autonav_asmc {
inline std::string bytes(const std::string& path) {
  std::ifstream file(path,std::ios::binary);
  if(!file)throw std::runtime_error("missing WOMD road file: "+path);
  return std::string(std::istreambuf_iterator<char>(file),{});
}
inline std::string sha256(const std::string& data) {
  unsigned char hash[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char*>(data.data()),data.size(),hash);
  std::ostringstream out;
  for(unsigned char x:hash)out<<std::hex<<std::setw(2)<<std::setfill('0')<<int(x);
  return out.str();
}
inline void verify_product(const std::string& path,const std::string& expected) {
  auto data=bytes(path);
  const std::string field="\"product_sha256\":\""+expected+"\",";
  const auto at=data.find(field);
  if(expected.size()!=64||at==std::string::npos||data.find(field,at+1)!=std::string::npos)
    throw std::runtime_error("noncanonical WOMD product identity");
  data.erase(at,field.size());
  if(sha256(data)!=expected)throw std::runtime_error("WOMD product bytes mismatch");
}
}
