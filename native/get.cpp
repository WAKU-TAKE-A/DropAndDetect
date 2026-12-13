// DropAndDetect get client (native).
//
// Same interface and exit codes as get.py, without Python startup cost:
//   get [--timeout ms] [--out result.json] [--host 127.0.0.1] [--port 8765]
//   get <filename> [--timeout ms] [--out result.json]
//   get ping | get status [--port N]
// Exit codes: 0=done/ok 2=timeout 3=not_found/error 4=connect failure
//             64=argument error
//
// The server response (one line of JSON) is written as-is to --out or
// stdout; get.py pretty-prints it, this client does not reformat.
//
// Build:
//   Windows (MSVC): cl /EHsc /O2 get.cpp ws2_32.lib /Fe:get.exe
//   Linux:          g++ -O2 -std=c++17 -o get get.cpp
//
// Note: the filename argument is passed through as bytes (UTF-8 assumed).
// On Windows, non-ASCII filenames depend on the console code page;
// ASCII filenames (the expected HALCON case) are unaffected.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
typedef SOCKET socket_t;
static const socket_t kInvalid = INVALID_SOCKET;
static void close_socket(socket_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>
typedef int socket_t;
static const socket_t kInvalid = -1;
static void close_socket(socket_t s) { close(s); }
#endif

static std::string json_escape(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

// Extract the value of the first "status" string field, or "" if absent.
static std::string extract_status(const std::string& json) {
    const std::string key = "\"status\"";
    size_t p = json.find(key);
    if (p == std::string::npos) return "";
    p = json.find(':', p + key.size());
    if (p == std::string::npos) return "";
    p = json.find('"', p);
    if (p == std::string::npos) return "";
    size_t q = json.find('"', p + 1);
    if (q == std::string::npos) return "";
    return json.substr(p + 1, q - p - 1);
}

static int exit_for_status(const std::string& status) {
    if (status == "done" || status == "ok") return 0;
    if (status == "timeout") return 2;
    return 3;  // not_found / error / anything unexpected
}

int main(int argc, char** argv) {
    std::string host = "127.0.0.1";
    std::string out_path;
    std::string target;
    bool has_target = false;
    int port = 8765;
    long timeout_ms = 5000;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s needs a value\n", name);
                std::exit(64);
            }
            return argv[++i];
        };
        if (a == "--host") host = need_value("--host");
        else if (a == "--port") port = std::atoi(need_value("--port"));
        else if (a == "--timeout") timeout_ms = std::atol(need_value("--timeout"));
        else if (a == "--out") out_path = need_value("--out");
        else if (a == "-h" || a == "--help") {
            std::printf("usage: get [filename|ping|status] "
                        "[--timeout ms] [--out file] [--host H] [--port N]\n");
            return 0;
        } else if (a.rfind("--", 0) == 0) {
            std::fprintf(stderr, "error: unknown option: %s\n", a.c_str());
            return 64;
        } else if (!has_target) {
            target = a;
            has_target = true;
        } else {
            std::fprintf(stderr, "error: at most one filename\n");
            return 64;
        }
    }

    std::string payload;
    long wait_ms;
    if (has_target && (target == "ping" || target == "status")) {
        payload = "{\"cmd\": \"" + target + "\"}";
        wait_ms = 5000;
    } else if (!has_target) {
        payload = "{\"cmd\": \"get\", \"timeout_ms\": " +
                  std::to_string(timeout_ms) + "}";
        wait_ms = timeout_ms;
    } else {
        payload = "{\"cmd\": \"get\", \"name\": \"" + json_escape(target) +
                  "\", \"timeout_ms\": " + std::to_string(timeout_ms) + "}";
        wait_ms = timeout_ms;
    }
    payload += "\n";

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "error: WSAStartup failed\n");
        return 4;
    }
#endif

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    std::string port_str = std::to_string(port);
    if (getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0) {
        std::fprintf(stderr, "error: cannot resolve %s:%d\n",
                     host.c_str(), port);
        return 4;
    }
    socket_t sock = kInvalid;
    for (addrinfo* ai = res; ai; ai = ai->ai_next) {
        sock = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (sock == kInvalid) continue;
        if (connect(sock, ai->ai_addr, static_cast<int>(ai->ai_addrlen)) == 0)
            break;
        close_socket(sock);
        sock = kInvalid;
    }
    freeaddrinfo(res);
    if (sock == kInvalid) {
        std::fprintf(stderr, "error: connect failed %s:%d\n",
                     host.c_str(), port);
        return 4;
    }

    long recv_timeout_ms = wait_ms + 5000;
#ifdef _WIN32
    DWORD tv = static_cast<DWORD>(recv_timeout_ms);
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO,
               reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
    timeval tv{};
    tv.tv_sec = recv_timeout_ms / 1000;
    tv.tv_usec = (recv_timeout_ms % 1000) * 1000;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif

    size_t sent = 0;
    while (sent < payload.size()) {
        int n = send(sock, payload.data() + sent,
                     static_cast<int>(payload.size() - sent), 0);
        if (n <= 0) {
            std::fprintf(stderr, "error: send failed\n");
            close_socket(sock);
            return 4;
        }
        sent += static_cast<size_t>(n);
    }

    std::string buf;
    char chunk[65536];
    while (buf.find('\n') == std::string::npos) {
        int n = recv(sock, chunk, sizeof(chunk), 0);
        if (n < 0) {
            std::fprintf(stderr, "error: recv failed / timed out\n");
            close_socket(sock);
            return 4;
        }
        if (n == 0) break;
        buf.append(chunk, static_cast<size_t>(n));
    }
    close_socket(sock);

    // Keep only the first line.
    size_t nl = buf.find('\n');
    std::string line = (nl == std::string::npos) ? buf : buf.substr(0, nl);
    if (line.empty()) {
        std::fprintf(stderr, "error: empty response\n");
        return 3;
    }

    if (!out_path.empty()) {
        FILE* f = std::fopen(out_path.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "error: cannot open %s\n", out_path.c_str());
            return 3;
        }
        std::fwrite(line.data(), 1, line.size(), f);
        std::fputc('\n', f);
        std::fclose(f);
    } else {
        std::printf("%s\n", line.c_str());
    }
    return exit_for_status(extract_status(line));
}
