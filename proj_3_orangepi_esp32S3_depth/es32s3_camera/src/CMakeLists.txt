idf_component_register(SRCS "main.cpp" "cam_ai.cpp" "web_server.cpp"
                       INCLUDE_DIRS "."
                       REQUIRES esp_wifi esp_event esp_netif nvs_flash esp_psram esp_http_server esp_timer lwip)


