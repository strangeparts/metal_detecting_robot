#include <Wire.h>
#include <Arduino_RouterBridge.h>
#include <SparkFun_u-blox_GNSS_v3.h>
#include "VescUart.h"
#include <zephyr/drivers/i2c.h>

// IMU selection — set exactly one to true
#define USE_BNO055 false
#define USE_BNO085 true

#if USE_BNO055
  #include <Adafruit_Sensor.h>
  #include <Adafruit_BNO055.h>
  #include <utility/imumaths.h>
#elif USE_BNO085
  #include <Adafruit_BNO08x.h>
#endif

bool DO_GPS = true;
#define MAX_RTCM_LEN 2000 // Max bytes for RTCM message

bool DO_IMU = true;
#if USE_BNO055
  #define IMU_FUSION_MODE OPERATION_MODE_COMPASS
#endif
#define KEEPALIVE_INTERVAL_MS 100

#if USE_BNO055
  Adafruit_BNO055 bno = Adafruit_BNO055(55, 0x28, &Wire1); // 55 Is a "default" ID we define but i think its more to do with adafruit
#elif USE_BNO085
  // Adafruit_BNO08x whose begin_I2C() can be retried.
  //
  // The library keeps one SHTP session (shtp.c, MAX_INSTANCES 1) and never
  // releases it when _init() fails after opening it, which means
  // sh2_getProdIds() failing. (sh2_open() returns SH2_OK even when its wait
  // for the reset advert times out, so that case surfaces there too.) The
  // next begin_I2C() then finds no free session and fails at once, as does
  // every one after.
  // So close the leaked session before opening another.
  //
  // session_open is exact, not a guess, which matters because sh2_close()
  // on a session that was never opened dereferences null: the base _init()
  // calls sh2_open() unconditionally, sh2_open() allocates the SHTP
  // instance before anything that can fail, and the instance is always free
  // at that point because the previous one was just closed here. An attempt
  // that fails earlier, in begin_I2C()'s address check, never reaches
  // _init() and leaves the flag alone.
  class RetryableBNO08x : public Adafruit_BNO08x {
   public:
    using Adafruit_BNO08x::Adafruit_BNO08x;
   protected:
    bool _init(int32_t sensor_id) override {
      if (session_open) {
        sh2_close();
        session_open = false;
      }
      session_open = true;
      return Adafruit_BNO08x::_init(sensor_id);
    }
   private:
    bool session_open = false;
  };
  RetryableBNO08x bno085(-1);
  sh2_SensorValue_t sensorValue;
  float cached_heading_085 = 0.0f; // Cached heading from BNO085 polling
#endif

uint8_t rtcmBuffer[MAX_RTCM_LEN]; // Buffer for RTCM messages
uint16_t rtcmBytesCollected = 0;
// The u-blox reports how many bytes it has queued in registers 0xFD/0xFE.
// Reading them needs a write of the register address followed by a REPEATED
// START and the read. SparkFun's stock SfeI2C asks for that with
// endTransmission(false), but the Zephyr core's Wire ignores the flag and
// always sends a STOP. The receiver then reads from the data-stream register
// (0xFF), which returns 0xFF when empty: the count came back as 0xFFFF
// (masked to 32767), and every getPVT() drained ~32KB of 0xFF filler at
// bus speed - ~0.8s per call, which held loop() to ~1.5Hz and starved the
// IMU drain, the VESC keepalive and the PVT cache along with it.
//
// This bus does the count read with i2c_write_read() (a real repeated
// start) and keeps Wire1 for everything else, exactly as SfeI2C does.
class ZephyrUbloxI2C : public SparkFun_UBLOX_GNSS::GNSSDeviceBus {
 public:
  ZephyrUbloxI2C(TwoWire &wire, const struct device *dev, uint8_t address)
      : _wire(wire), _dev(dev), _address(address) {}

  bool ping() override {
    _wire.beginTransmission(_address);
    return _wire.endTransmission() == 0;
  }

  uint16_t available() override {
    uint8_t reg = 0xFD;
    uint8_t buf[2] = {0, 0};
    if (i2c_write_read(_dev, _address, &reg, 1, buf, 2) != 0) return 0;
    return (uint16_t)buf[0] << 8 | buf[1];
  }

  uint8_t writeBytes(uint8_t *data, uint8_t length) override {
    if (length == 0) return 0;
    _wire.beginTransmission(_address);
    uint8_t written = _wire.write((const uint8_t *)data, length);
    return _wire.endTransmission() == 0 ? written : 0;
  }

  uint8_t readBytes(uint8_t *data, uint8_t length) override {
    if (length == 0) return 0;
    uint8_t got = _wire.requestFrom(_address, (size_t)length);
    for (uint8_t i = 0; i < got; i++) *data++ = _wire.read();
    return got;
  }

  // SPI-only hooks; unused on I2C.
  uint8_t writeReadBytes(const uint8_t *, uint8_t *, uint8_t) override { return 0; }
  void startWriteReadByte() override {}
  void writeReadByte(const uint8_t *, uint8_t *) override {}
  void writeReadByte(const uint8_t, uint8_t *) override {}
  void endWriteReadByte() override {}

 private:
  TwoWire &_wire;
  const struct device *_dev;
  uint8_t _address;
};

// The receiver is used from two threads: loop() drains it (getPVT()) and the
// Bridge thread pushes RTCM into it (commit_rtcm_message() -> pushRawData()).
// The Zephyr bus mutex only serialises single transfers, and the core's Wire
// is not thread-safe above that: beginTransmission() resets the RX ring as
// well as the TX one, so a Bridge-thread RTCM write landing between loop()'s
// requestFrom() and its read()s turned the rest of that read into 0xFF filler
// and corrupted the UBX stream. SparkFun's library has lock()/unlock() hooks
// for exactly this ("override this class ... take and give a mutex"); it
// takes them around checkUbloxInternal(), sendCommand() and pushRawData().
//
// Bounded, not K_FOREVER: a lock that cannot be had in time just costs one
// getPVT() (no fresh fix this iteration) or one RTCM frame (counted in
// rtcm_commit_fail_count), and the longest normal holder - a 2000-byte RTCM
// push at 400kHz - is ~50ms. k_mutex is recursive, so a library call that
// locks inside another locked call on the same thread is fine.
struct k_mutex gnss_lib_mutex;  // k_mutex_init() in setup()
static const uint32_t GNSS_LOCK_WAIT_MS = 500;

class UbloxGnssZephyr : public DevUBLOXGNSS {
 public:
  explicit UbloxGnssZephyr(ZephyrUbloxI2C &bus) : _bus(bus) {}
  bool begin(uint16_t maxWait = kUBLOXGNSSDefaultMaxWait) {
    setCommunicationBus(_bus);
    return init(maxWait, false);
  }
 protected:
  bool lock(void) override { return k_mutex_lock(&gnss_lib_mutex, K_MSEC(GNSS_LOCK_WAIT_MS)) == 0; }
  void unlock(void) override { k_mutex_unlock(&gnss_lib_mutex); }
 private:
  ZephyrUbloxI2C &_bus;
};

// Wire1 is i2c4 (the QWIIC connector) on the Uno Q.
ZephyrUbloxI2C gnss_bus(Wire1, DEVICE_DT_GET(DT_NODELABEL(i2c4)), 0x42);
UbloxGnssZephyr gnss(gnss_bus);
VescUart vesc;
// Starts false so that nothing is sent to the VESCs before Python's first
// motor command. A keepalive issued before anything has been commanded would
// reset the VESCs' own dead-man timeout on behalf of a controller that has
// not spoken yet, and (with the dead-man below) would trip it 1.5s after
// every boot. note_motor_command() is what turns this on.
bool send_keepalive = false;
unsigned long last_keepalive_time = 0;
// One owner at a time on the VESC UART (Serial1). Bridge handlers run one at
// a time on the Bridge thread, so the only other user is loop()'s keepalive.
// Without this the Bridge thread (priority 5) could preempt loop() (14)
// part-way through a keepalive frame and write its own frame into the
// middle of it; the VESC drops the garbled bytes on their CRC, losing a
// motor command or timing out a tachometer read.
//
// Hold it for a whole transaction: request plus reply. loop() never waits
// for it (a skipped keepalive retries on the next pass), and the Bridge
// side waits at most VESC_LOCK_WAIT_MS so that a lock that somehow stays
// held cannot hang every other RPC. A k_mutex has priority inheritance, so
// the Bridge thread waiting on loop() lifts loop() to priority 5 for the
// millisecond its keepalive takes.
struct k_mutex vesc_uart_mutex;  // k_mutex_init() in setup()
#define VESC_LOCK_WAIT_MS 50
// Bridge-side VESC calls that gave up waiting for the UART. Each one is a
// dropped motor command or a skipped tachometer read; non-zero means
// something held the UART for longer than a keepalive should.
uint32_t vesc_lock_timeout_count = 0;

struct VescUartLock {
  bool held;
  explicit VescUartLock(k_timeout_t wait) : held(k_mutex_lock(&vesc_uart_mutex, wait) == 0) {}
  ~VescUartLock() { if (held) k_mutex_unlock(&vesc_uart_mutex); }
};

// For the Bridge handlers: waits up to VESC_LOCK_WAIT_MS and counts a miss.
#define VESC_BRIDGE_LOCK(name) \
  VescUartLock name(K_MSEC(VESC_LOCK_WAIT_MS)); \
  if (!name.held) vesc_lock_timeout_count++;

// Motor-command dead-man.
//
// Python's control loop sends a setRPM to each wheel every tick, in every
// state: STOPPED commands zero, SCANNING commands v_L/v_R, the drivers
// command speeds, and the failsafe commands a stop. Each VESC has its own
// dead-man timeout, but loop()'s COMM_ALIVE keepalives keep resetting it, and
// send_keepalive is only ever cleared by the Bridge "stop" handler - which
// Python never calls. So once Python has driven the robot once, the sketch
// keeps the VESCs' timeout from ever expiring. If the Python process then
// dies mid-drive (a crash, `app stop`, a container restart of about 20s) the
// VESCs hold their last RPM setpoint indefinitely: a runaway robot.
//
// So keep our own clock on when Python last commanded a motor, and stop
// feeding the VESCs' dead-man once it goes stale. 1500ms is more than five
// times a normal Python tick (a SCANNING tick is roughly 250ms: an RTCM
// drain, six Bridge calls, and two setRPMs), so it cannot false-trip in
// normal operation - while a Python stall that long is exactly the case where
// the wheels have to stop.
#define MOTOR_CMD_DEADMAN_MS 1500
uint32_t last_motor_cmd_ms = 0;
bool deadman_tripped = false;
uint32_t deadman_trip_count = 0;

// Cached GNSS data to avoid slow calls
//
// The position is one PVT: refresh_gps_cache() (loop()) writes lat, lon, alt
// and bumps pvt_count, and the Bridge handlers read them on the Bridge thread,
// which runs at a higher priority and so can preempt loop() between those
// stores - or inside one, since a double is two 32-bit words on this core.
// Hold gnss_pose_mutex for every access to the three, and wherever pvt_count
// is read alongside them, so a reader sees all of one fix and the pvt_count
// that goes with it. (pvt_count alone is one aligned word and needs no lock.)
// The hold is a handful of stores or loads, never a library call or a bus
// transfer.
double cached_latitude = 0.0;
double cached_longitude = 0.0;
double cached_altitude = 0.0;
struct k_mutex gnss_pose_mutex;  // k_mutex_init() in setup()
uint8_t carrier_solution = 0;
float hor_acc = 0.0;
float vert_acc = 0.0;
float cached_signal_strength = 0.0;
uint8_t cached_satellite_count = 0;
float cached_accuracy = 0.0;
// Diagnostic: counts how many times getPVT() returned true since boot.
// Exposed via get_gnss_info so Python can measure the actual PVT rate.
uint32_t pvt_count = 0;
// Arduino-side jitter measurement. Each time getPVT() returns true we
// record millis() and compute the gap vs the previous one. Comparing
// pvt_gap_max_ms / pvt_gap_last_ms to what Python sees tells us whether
// large GPS-update intervals are caused by the loop() stalling (large
// here) or by Python failing to poll often enough (small here, large
// from Python's view).
uint32_t pvt_last_ms = 0;
uint32_t pvt_gap_last_ms = 0;
uint32_t pvt_gap_max_ms = 0;
// Diagnostic: counts how many times loop() has iterated since boot.
// Compare against pvt_count to tell whether the Arduino is failing to
// iterate or failing to drain PVTs.
uint32_t loop_count = 0;
// Diagnostic: total millis() spent inside the body of loop() since boot.
// Combined with loop_count and a wall-clock delta, lets us figure out
// whether loop() is iterating fast but rarely, or running slowly.
uint32_t loop_body_ms = 0;
// Diagnostic: largest single loop() body duration in milliseconds since
// boot. If this is huge, something inside loop() is occasionally blocking.
uint32_t loop_body_max_ms = 0;
// Diagnostic: total millis() spent inside refresh_gps_cache (checkUblox +
// getPVT), summed across all loop() iterations.
uint32_t loop_gps_ms = 0;
// Diagnostic: total millis() spent inside the once-per-10s heavy GNSS info
// block.
// Diagnostic: total millis() spent in checkUblox() vs getPVT() inside
// refresh_gps_cache(), to split the GPS cost.
uint32_t loop_checkublox_ms = 0;
uint32_t loop_getpvt_ms = 0;
// Diagnostic: worst single getPVT() since boot, in microseconds. A healthy
// drain is a few ms; hundreds of ms means the byte-count read is broken
// again (see ZephyrUbloxI2C) and getPVT() is draining 0xFF filler.
uint32_t getpvt_us_max = 0;
// Diagnostic: total millis() spent inside drain_bno085_events(). When
// the BNO085 is wedged each getSensorEvent() can stall on the Zephyr
// I2C timeout — if this grows fast it confirms the IMU is what's
// stretching loop body / PVT gaps.
uint32_t loop_imu_ms = 0;
// Diagnostic: receiver's actual configured navigation frequency, populated
// in setup() right after setNavigationFrequency().
uint8_t configured_nav_freq = 0;

// BNO085 wedge detection. last_event_ms is bumped every time
// getSensorEvent() returns a fresh ARVR_STABILIZED_RV reading. If the
// chip stops producing events for 3s we mark it dead and stop calling
// getSensorEvent() — otherwise each call can stall on Zephyr's I2C
// timeout when the chip is wedged, stretching loop body / PVT gap by
// 1-2 seconds every iteration. A power-cycle is the only way out.
// The 3s is wall time minus any gap between two drains longer than
// BNO085_LOOP_STALL_MS: a stall elsewhere in loop() is not held against the
// chip (see drain_bno085_events()).
uint32_t bno085_last_event_ms = 0;
const uint32_t BNO085_WEDGE_MS = 3000;
// millis() when the previous drain_bno085_events() finished. A gap from
// there to the next drain longer than BNO085_LOOP_STALL_MS is loop() stalled
// somewhere else. A normal pass is a few ms; a GNSS begin() retry ~1.5s.
uint32_t bno085_last_drain_ms = 0;
const uint32_t BNO085_LOOP_STALL_MS = 500;
// Most events one drain reads. At 50Hz loop() keeps up with a handful per
// pass; the cap only matters if the chip somehow kept answering forever,
// which would otherwise hold loop() inside the drain.
const int BNO085_MAX_EVENTS_PER_DRAIN = 32;
uint32_t bno085_event_count = 0;
// Boot diagnostics. do_imu / imu_dead report *that* the IMU is unusable;
// these report *where* it failed, which is the difference between a wiring
// fault and a wedged chip when you're standing next to the robot.
//   boot_probe_rc  return of the 1-byte i2c_read to 0x4A: 0 = the chip ACKed
//                  its address, negative = errno (-EIO / -ENODEV etc). -999
//                  means the probe never ran. On this branch a nonzero value
//                  most likely means the D20/D21 rewire is wrong or absent.
//   boot_begin_ok  whether begin_I2C() then completed the SHTP handshake. A
//                  clean probe with begin_ok false is a chip that is present
//                  and talking but not coming up.
int32_t boot_probe_rc = -999;
// How many probe + begin_I2C() attempts setup() made (1 = first try worked;
// BNO085_BEGIN_ATTEMPTS + 1 = every attempt failed).
const int BNO085_BEGIN_ATTEMPTS = 5;
int boot_begin_attempts = 0;
// gnss.begin() attempts so far, in setup() and from loop()'s retry; 1 = the
// first try worked. gnss_begin_log has one entry per attempt.
const int GNSS_BEGIN_ATTEMPTS = 2;
const uint32_t GNSS_RETRY_INTERVAL_MS = 5000;
// Per-poll wait inside begin(). A healthy receiver answers in ~100ms; the
// library tries the poll three times, so one failed attempt blocks for about
// 3x this. Kept short because loop() retries with it: the library default
// (1100ms, 3.3s per failed attempt) would stall loop() for 3.3s each time,
// and the IMU drain and the VESC keepalive both wait on it. (That stall used
// to latch a healthy BNO085 as dead too; drain_bno085_events() now forgives
// time loop() spends away from the IMU.)
const uint16_t GNSS_BEGIN_MAX_WAIT_MS = 400;
int gnss_begin_attempts = 0;
// Written by gnss_try_begin() (setup() and loop()'s retry), read by
// get_gnss_info() on the Bridge thread. A String reassignment frees the old
// buffer, so an unguarded read from the other thread can copy freed memory.
// Hold gnss_log_mutex for every access.
String gnss_begin_log = "";
struct k_mutex gnss_log_mutex;  // k_mutex_init() in setup()
// True while the receiver failed its startup and loop() is still retrying.
bool gnss_retry_pending = false;
uint32_t gnss_last_retry_ms = 0;
bool boot_begin_ok = false;
// Every getSensorEvent() that returned true, whatever the report id. If this
// advances while bno085_event_count doesn't, the chip is alive and streaming
// but sending something other than ARVR_STABILIZED_RV.
uint32_t bno085_total_events = 0;
bool bno085_dead = false;
// Last fix_type observed by refresh_gps_cache(). Used by get_gnss_info()
// so the response stays coherent even when we add code paths that skip
// the I2C read.
uint8_t cached_fix_type = 0;
// PVT flags.diffSoln: true once the receiver has applied differential
// corrections, i.e. RTCM is actually reaching and being parsed by it.
bool cached_diff_soln = false;
// Last PDOP observed by refresh_gps_cache(), already scaled to real units.
// Cached for the same reason as cached_fix_type: gnss.getPDOP() does I2C on
// the shared bus and clears the parsed-packet flags, so calling it from the
// Bridge worker thread can consume a PVT that loop() then never sees.
float cached_pdop = 99.9f;
// Worst-case duration of a single refresh_gps_cache() call. Helps
// locate which call is responsible when pvt_gap_max_ms spikes.
uint32_t loop_gps_max_ms = 0;
// Diagnostic: time spent pushing RTCM to the receiver, and how many pushes.
// gnss.pushRawData() is a real I2C write running on the Bridge worker
// thread, so after this change it is the ONLY remaining source of bus
// contention with loop() - and therefore the only candidate for a
// pvt_gap_max_ms spike that could not otherwise be ruled in or out from the
// JSON. send_rtcm_chunk() is just a memcpy into rtcmBuffer, so there is
// nothing to time there.
uint32_t bridge_rtcm_ms = 0;
uint32_t bridge_rtcm_max_ms = 0;
uint32_t rtcm_commit_count = 0;
// Commits whose pushRawData() failed (frame dropped). Non-zero in the field
// means the I2C bus to the receiver is hiccuping.
uint32_t rtcm_commit_fail_count = 0;

long tachometer_left = 0;
long tachometer_right = 0;
// The left drive VESC sits behind the right one on CAN; the right one is on
// the UART (CAN id 0 in VescUart calls means "the local controller").
#define LEFT_VESC_CAN_ID 55
// Monotonic since boot, reported in get_gnss_info. A wrong reply is one
// read_tachometer() threw away because the other controller sent it.
uint32_t vesc_tacho_read_fail_count = 0;
uint32_t vesc_tacho_wrong_reply_count = 0;

// Forward declarations — static functions don't get auto-prototypes
// from arduino-cli's preprocessor.
static void drain_bno085_events();
static void service_imu_command();
static void note_motor_command();

// ---------------------------------------------------------------------------
// IMU commands from the Bridge thread, run by loop().
//
// Bridge.provide() handlers run on RouterBridge's own thread (priority 5,
// above the main thread's 14), concurrently with loop(). save_imu_calibration()
// and set_imu_calibration_config() used to call the SH-2 library straight from
// there, while loop() was inside bno085.getSensorEvent() pumping the same SHTP
// stream. Neither SH-2's state nor its I2C traffic is thread-safe: an SHTP read
// is a header transfer then a body transfer, and the other thread can land in
// between. On 2026-12-02 the second save_imu_calibration hung the MCU. The
// SH-2 command ops have no timeout (sh2.c opProcess(), timeout_us 0), so once
// the reply was lost to the race the Bridge thread polled the bus for it
// forever - in k_busy_wait, at a priority that starved loop() too. Every
// Bridge call timed out and only a reflash brought it back.
//
// So the handlers post the request here, loop() runs it right after its IMU
// drain (keeping every SH-2 call on one thread), and the handler waits for the
// result with a bounded timeout.
//
// Bridge.provide_safe() looks like the library's answer to this, but in
// RouterBridge 0.4.4 (and upstream main as of 2026-12-02) it is not: the
// Bridge thread's update() calls get_rpc() with no tag filter, so it takes
// "__safe__" methods too, and they run on whichever thread decodes the
// request first.
//
// State: IDLE -> POSTED (handler) -> RUNNING (loop) -> DONE (loop) -> IDLE
// (handler). A handler that times out withdraws a POSTED request; one that
// loop() already started runs to completion, and the next request clears the
// DONE nobody is waiting for. Only the Bridge thread posts, and it runs one
// handler at a time.
// ---------------------------------------------------------------------------
static const atomic_val_t IMU_CMD_IDLE = 0;
static const atomic_val_t IMU_CMD_POSTED = 1;
static const atomic_val_t IMU_CMD_RUNNING = 2;
static const atomic_val_t IMU_CMD_DONE = 3;
atomic_t imu_cmd_state = ATOMIC_INIT(0);  // reported as "imu_cmd" in get_gnss_info
enum ImuCmdKind : uint8_t { IMU_CMD_SET_CAL_CONFIG, IMU_CMD_SAVE_DCD };
static ImuCmdKind imu_cmd_kind = IMU_CMD_SAVE_DCD;
static uint8_t imu_cmd_arg = 0;
static int imu_cmd_rc = 0;
struct k_sem imu_cmd_done;  // k_sem_init() in setup()
// How long a handler waits for loop() to run its command. It has to cover a
// loop() iteration that includes a GNSS begin() retry (~1.5s) plus the SH-2
// round trip, and stay well under the 10s Bridge timeout.
static const uint32_t IMU_CMD_WAIT_MS = 3000;

// ---------------------------------------------------------------------------
// Bench-test hook: stall loop() on purpose.
//
// debug_stall_loop(ms) asks loop() to block for ms (at most 10s) right after
// its IMU drain. It stands in for the paths that really do stall loop() - a
// GNSS begin() retry, a slow IMU command - so a bench test can show that a
// stall elsewhere in loop() no longer latches a healthy BNO085 as dead.
//
// Safe to leave in: nothing calls it but a person at the bot, and the stall
// it makes is one the firmware has to survive anyway. Don't use it while the
// robot is driving: for the length of the stall loop() stops refreshing GPS
// and sending VESC keepalives, and the Python side's GNSS-stale failsafe
// will (correctly) stop motion.
// ---------------------------------------------------------------------------
static const int DEBUG_STALL_MAX_MS = 10000;
atomic_t debug_stall_request_ms = ATOMIC_INIT(0);

bool debug_stall_loop(int ms) {
  if (ms <= 0 || ms > DEBUG_STALL_MAX_MS) return false;
  atomic_set(&debug_stall_request_ms, ms);
  return true;
}

// ---------------------------------------------------------------------------
// Surviving an MCU reset (reflash / `app start`) without a power cycle.
//
// Two peers keep state across an MCU-only reset, and both were leaving the
// robot dead until someone cycled the batteries (reproduced 2026-12-01 with
// openocd resets; see the audit, finding #12):
//
// 1. arduino-router. If the reset lands while the MCU is part-way through
//    sending a message (a 1.5KB get_gnss_info reply, say), the router's
//    msgpack decoder sits inside that element waiting for the rest. The
//    rebooted MCU sends ~50 bytes (RouterBridge's 37-byte flush + "$/reset")
//    and then waits for the reply in a loop with no timeout - while the
//    router swallows those bytes as string content and never answers.
//    Deadlock: every Bridge.call from Python times out, forever.
//
//    bridge_preflight() runs before Bridge.begin() and does a handshake that
//    cannot hang: a block of throwaway bytes big enough to complete any
//    half-received message, then a "$/version" request, then a bounded wait
//    for the reply. No reply -> send it all again. Each round pushes 2KB more
//    into a stuck decoder, so it unsticks by itself.
//
// 2. The BNO085. Reset the MCU while the sensor is clocking out a byte and
//    it keeps waiting for clocks that never come; the boot probe then gets
//    -EIO and every later reset finds it in the same state.
//    i2c2_bus_recovery() clocks it out before Wire.begin().
// ---------------------------------------------------------------------------

// Rounds bridge_preflight() needed. 1 = the router answered straight away.
uint32_t bridge_preflight_rounds = 0;
// SCL pulses i2c2_bus_recovery() sent; negative if SDA was being held low
// when it started (i.e. the sensor really was stuck mid-byte).
int32_t i2c2_recovery_clocks = 0;

static const size_t BRIDGE_FLUSH_BYTES = 2048;       // > our largest Bridge message
static const uint32_t BRIDGE_PING_WAIT_MS = 500;
static const uint8_t BRIDGE_PING_ID = 0x7F;

static void bridge_preflight() {
  auto &port = ARDUINO_ROUTER_SERIAL;
  port.begin(115200);

  // msgpack-rpc request [0, id, "$/version", []]
  static const uint8_t ping[] = {0x94, 0x00, BRIDGE_PING_ID, 0xA9,
                                 '$', '/', 'v', 'e', 'r', 's', 'i', 'o', 'n', 0x90};
  for (;;) {
    bridge_preflight_rounds++;

    // One msgpack bin16 of zeros. A healthy router skips it as a single
    // invalid packet (one log line). A router stuck inside an old element
    // consumes as much as it needs, and whatever is left over parses as
    // harmless one-byte integers, so the request below stays aligned.
    port.write((uint8_t)0xC5);
    port.write((uint8_t)(BRIDGE_FLUSH_BYTES >> 8));
    port.write((uint8_t)(BRIDGE_FLUSH_BYTES & 0xFF));
    for (size_t i = 0; i < BRIDGE_FLUSH_BYTES; i++) port.write((uint8_t)0x00);
    port.write(ping, sizeof(ping));

    // The reply is [1, id, nil, "<version>"]: look for 0x94 0x01 <id>.
    uint8_t matched = 0;
    bool answered = false;
    uint32_t t0 = millis();
    while (!answered && (millis() - t0) < BRIDGE_PING_WAIT_MS) {
      while (port.available()) {
        uint8_t b = port.read();
        if (matched == 2 && b == BRIDGE_PING_ID) { answered = true; break; }
        if (matched == 1 && b == 0x01) matched = 2;
        else matched = (b == 0x94) ? 1 : 0;
      }
      if (!answered) delay(1);
    }
    if (!answered) continue;

    // Drain the rest of the reply so RouterBridge starts on a clean stream.
    uint32_t quiet_since = millis();
    while ((millis() - quiet_since) < 20) {
      while (port.available()) { port.read(); quiet_since = millis(); }
      delay(1);
    }
    return;
  }
}

static void i2c2_release(int pin) { pinMode(pin, INPUT_PULLUP); }
static void i2c2_drive_low(int pin) { pinMode(pin, OUTPUT); digitalWrite(pin, LOW); }

// Standard I2C bus recovery on i2c2 (SDA = D20, SCL = D21), open-drain style:
// lines are only ever driven low or released. At least 9 clocks with SDA
// released lets a slave finish whatever byte it was sending; then a STOP.
// Must run before Wire.begin(), which hands the pins to the I2C peripheral.
static void i2c2_bus_recovery() {
  i2c2_release(SDA);
  i2c2_release(SCL);
  delayMicroseconds(50);
  bool sda_was_low = (digitalRead(SDA) == LOW);

  int clocks = 0;
  for (; clocks < 32; clocks++) {
    if (clocks >= 9 && digitalRead(SDA) == HIGH) break;
    i2c2_drive_low(SCL);
    delayMicroseconds(10);
    i2c2_release(SCL);
    // Honour clock stretching (the BNO085 stretches), bounded.
    uint32_t t0 = micros();
    while (digitalRead(SCL) == LOW && (micros() - t0) < 2000) {}
    delayMicroseconds(10);
  }

  // STOP: SDA rises while SCL is high.
  i2c2_drive_low(SCL);
  delayMicroseconds(10);
  i2c2_drive_low(SDA);
  delayMicroseconds(10);
  i2c2_release(SCL);
  delayMicroseconds(10);
  i2c2_release(SDA);
  delayMicroseconds(10);

  i2c2_recovery_clocks = sda_was_low ? -clocks : clocks;
}

// One gnss.begin() attempt. Logs what the bus looked like first (the
// receiver's bytes-available register, read with a real repeated start) and
// how the attempt went, so a failed startup can be diagnosed afterwards from
// gnss_info without a debugger: "<n>:rc=<i2c rc>,avail=<bytes>,ms=<took>,ok=<0|1>;".
static bool gnss_try_begin() {
  gnss_begin_attempts++;
  if (gnss_begin_attempts > 1) {
    // The previous attempt failed. Push filler at the receiver: if its input
    // parser is part-way through a frame from before the reset, our polls
    // are being swallowed as that frame's payload. 1275 zero bytes is more
    // than the largest frame it can be waiting on (an RTCM3 frame is at most
    // 1029 bytes), so the parser finishes, rejects it and resynchronises.
    // Zeros outside a frame are ignored.
    //
    // This is an inference, not a proven mechanism: with the filler, all 4
    // failed first attempts seen so far cleared on the next try; without
    // it, 6 of 8 went on failing for ~20s. loop()'s retry is the backstop
    // if it is wrong.
    uint8_t filler[255] = {0};
    for (int i = 0; i < 5; i++) gnss_bus.writeBytes(filler, sizeof(filler));
  }
  const struct device *i2c4_dev = DEVICE_DT_GET(DT_NODELABEL(i2c4));
  uint8_t reg = 0xFD, count[2] = {0, 0};
  int rc = i2c_write_read(i2c4_dev, 0x42, &reg, 1, count, 2);
  uint32_t t0 = millis();
  bool ok = gnss.begin(GNSS_BEGIN_MAX_WAIT_MS);
  String entry = String(gnss_begin_attempts) + ":rc=" + String(rc) + ",avail=" +
                 String((count[0] << 8) | count[1]) + ",ms=" + String(millis() - t0) +
                 ",ok=" + String(ok ? 1 : 0) + ";";
  k_mutex_lock(&gnss_log_mutex, K_FOREVER);
  gnss_begin_log += entry;
  // Keep the tail: a receiver that stays down retries for as long as it is.
  if (gnss_begin_log.length() > 240) {
    gnss_begin_log = gnss_begin_log.substring(gnss_begin_log.length() - 240);
  }
  k_mutex_unlock(&gnss_log_mutex);
  return ok;
}

// Receiver configuration. Runs once gnss.begin() has succeeded, from setup()
// or from the retry in loop().
static void gnss_configure() {
  gnss.setI2COutput(COM_TYPE_UBX);
  // Bump from the SparkFun library's ATmega328-era default of 32 bytes per
  // transaction. The Zephyr Wire driver carries significant per-transaction
  // overhead, so a larger chunk size means fewer transactions to drain the
  // GNSS backlog each loop. 255 is the SparkFun API max (uint8_t).
  gnss.setI2CTransactionSize(255);
  gnss.setNavigationFrequency(5);
  // Reduce the inter-poll wait from the library's 100ms default. The
  // 5Hz receiver produces a PVT every 200ms; polling more frequently
  // means we drain in smaller chunks (less time per call) instead of
  // letting the buffer fill while we wait.
  // MUST come after setNavigationFrequency(): that call recomputes
  // i2cPollingWait as 1000/(navFreq*4) and would clobber this to 50.
  gnss.setI2CpollingWait(25);
  configured_nav_freq = gnss.getNavigationFrequency();
  gnss.setAutoPVT(true, true);
  // NAV-SAT is the only source of per-satellite C/N0 (NAV-PVT has none),
  // but it is a big message: 8 + 12*numSvs bytes, ~500 on a
  // multi-constellation ZED-F9P. Two things must both be true to use it
  // without the bus flooding that made checkUblox() take seconds per call:
  //
  //  - Rate, not frequency. rate = nav solutions between messages, so 50
  //    at 5Hz nav is one message per 10s. The old code left it at the nav
  //    rate (20Hz), i.e. ~200x this traffic.
  //  - AUTO, not polled. A polled response is matched on class/ID and
  //    routed into packetCfg, whose size init() leaves at MAX_PAYLOAD_SIZE
  //    (300) - so processUBX() sets overrun and abandons the sentence at
  //    numSvs >= 25, silently. An auto message is routed by autoLookup()
  //    into packetUBXNAVSAT instead, sized UBX_NAV_SAT_MAX_LEN (3068).
  //
  // implicitUpdate=false: the existing getPVT() drain in refresh_gps_cache()
  // parses whatever has arrived, so NAV-SAT costs no extra I2C and no
  // blocking call in loop().
  gnss.setAutoNAVSATrate(50, false);
}

void setup() {
  // Before anything can use them: gnss.begin() below takes gnss_lib_mutex, and
  // the Bridge handlers registered below use the rest.
  k_mutex_init(&gnss_lib_mutex);
  k_mutex_init(&gnss_log_mutex);
  k_mutex_init(&gnss_pose_mutex);
  k_mutex_init(&vesc_uart_mutex);
  k_sem_init(&imu_cmd_done, 0, 1);

  // Two buses, one sensor each. The BNO085 and the u-blox shared i2c4 (QWIIC)
  // until now, and both loop() and the Bridge worker thread serialise on the
  // same Zephyr mutex to reach it - which is what made a wedged IMU stretch
  // the PVT gap and a slow GNSS starve the IMU. Splitting them means neither
  // can block the other at the driver level rather than by scheduling.
  //
  // REQUIRES A REWIRE: the BNO085 moves off the QWIIC connector onto D20/D21.
  // With the sensor still on QWIIC this build will fail its probe and come up
  // with DO_IMU false.
  Wire1.begin();
  Wire1.setClock(400000); // Wire1 = i2c4 (QWIIC) — u-blox GNSS only.
  i2c2_bus_recovery();
  Wire.begin();
  Wire.setClock(100000);  // Wire = i2c2 (D20/D21) - BNO085 only. The 100kHz is
                          // deliberate and is the intended steady state, not a
                          // pending TODO: it steps i2c2 down from the
                          // devicetree's I2C_BITRATE_FAST, and the on-robot
                          // soak validated the bus at this speed. Bus bandwidth
                          // is not what limits the IMU - the 50Hz report is
                          // gated by draining it once per loop(), and loop()
                          // runs at ~350Hz since the u-blox byte-count fix
                          // (ZephyrUbloxI2C). Raising this to 400kHz is an
                          // option if bandwidth ever does become the limit,
                          // not outstanding work.
  pinMode(4, OUTPUT); // Relay pins
  pinMode(5, OUTPUT);
  pinMode(6, OUTPUT);
  pinMode(7, OUTPUT);

  // Bring the Bridge up BEFORE sensor init. If the BNO085 or u-blox is in a
  // wedged state, begin_I2C / gnss.begin can hang for arbitrarily long. With
  // Bridge already running, Python can still talk to the bot (handlers just
  // return zero / cached values) instead of crash-looping on Bridge timeouts.
  // Setup for VESC also moved up so its handlers register early.
  // The VESC is on D0/D1 (usart1). Since arduino:zephyr 1.x the Uno Q's
  // `Serial` is an alias for the Bridge Monitor (the variant defines
  // ARDUINO_ROUTERBRIDGE_PROVIDES_SERIAL), and the D0/D1 UART is `Serial1`.
  // On `Serial` every VESC command went to the Linux side and the wheels
  // never moved.
  Serial1.begin(115200);
  vesc.setSerialPort(&Serial1);

  bridge_preflight();
  Bridge.begin(115200);
  Bridge.provide("get_heading", get_heading);
  Bridge.provide("get_longitude", get_longitude);
  Bridge.provide("get_latitude", get_latitude);
  Bridge.provide("get_altitude", get_altitude);
  Bridge.provide("set_relay_state", set_relay_state);
  Bridge.provide("get_mag_calibration_status", get_mag_calibration_status);
  Bridge.provide("get_accel_calibration_status", get_accel_calibration_status);
  Bridge.provide("get_gyro_calibration_status", get_gyro_calibration_status);
  Bridge.provide("get_sys_calibration_status", get_sys_calibration_status);
  Bridge.provide("send_rtcm_chunk", send_rtcm_chunk);
  Bridge.provide("commit_rtcm_message", commit_rtcm_message);

  Bridge.provide("get_gps_vertical_accuracy", get_gps_vertical_accuracy);
  Bridge.provide("get_gps_horizontal_accuracy", get_gps_horizontal_accuracy);
  Bridge.provide("get_carrier_solution", get_carrier_solution);

  // RTK/GNSS status methods
  Bridge.provide("get_rtk_status", get_rtk_status);
  Bridge.provide("get_rtk_accuracy", get_rtk_accuracy);
  Bridge.provide("get_rtk_age", get_rtk_age);
  Bridge.provide("get_satellite_count", get_satellite_count);
  Bridge.provide("get_signal_strength", get_signal_strength);
  Bridge.provide("get_gnss_info", get_gnss_info);
  Bridge.provide("get_gnss_debug", get_gnss_debug);

  Bridge.provide("setRPM", setRPM);
  Bridge.provide("getTachometerReadingLeft", getTachometerReadingLeft);
  Bridge.provide("getTachometerReadingRight", getTachometerReadingRight);
  Bridge.provide("setCurrent", setCurrent);
  Bridge.provide("setDuty", setDuty);
  Bridge.provide("stop", stop);
  Bridge.provide("sendKeepalive", sendKeepalive);
  Bridge.provide("vesc_stage", vesc_stage);
  Bridge.provide("vesc_txn", vesc_txn);

  Bridge.provide("set_imu_calibration_config", set_imu_calibration_config);
  Bridge.provide("save_imu_calibration", save_imu_calibration);
  Bridge.provide("debug_stall_loop", debug_stall_loop);

#if USE_BNO055
  if (DO_IMU && !bno.begin()) {
    DO_IMU = false;
  }
  if (DO_IMU) {
    bno.setExtCrystalUse(true);
    bno.setMode(IMU_FUSION_MODE);
    delay(100);
  }
#elif USE_BNO085
  delay(300); // let the BNO085 finish power-up before the first I2C transaction
  // The BNO085's state survives an Arduino MCU reset, so it can come up
  // wedged from the previous session. Probe with a 1-byte read first —
  // if the chip won't ACK, mark IMU dead and keep booting instead of
  // letting begin_I2C() hang setup() (which would crash-loop the Python
  // app on get_altitude timeout). i2c_recover_bus() is unimplemented on
  // the STM32U5 Zephyr driver (returns -ENOSYS); i2c2_bus_recovery() does
  // the same job on the raw pins before Wire.begin().
  if (DO_IMU) {
    // BNO085 now lives on i2c2 (Wire / D20+D21). Probe before begin_I2C so a
    // wedged chip doesn't hang setup() inside the SHTP handshake.
    const struct device *i2c2_dev = DEVICE_DT_GET(DT_NODELABEL(i2c2));
    uint8_t probe_byte = 0;
    // Retry: after an MCU-only reset the first attempt fails about half
    // the time even though the bus is healthy and the probe above ACKed
    // (5 of 12 reset-under-load boots on 2026-12-01; the very next attempt
    // succeeds). Those failures were in begin_I2C()'s own address check.
    // A failure further in, inside the SHTP handshake, has not been seen on
    // the bot but would leak the library's only session; RetryableBNO08x
    // closes it so these retries still mean something.
    for (boot_begin_attempts = 1; boot_begin_attempts <= BNO085_BEGIN_ATTEMPTS; boot_begin_attempts++) {
      boot_probe_rc = i2c_read(i2c2_dev, &probe_byte, 1, 0x4A);
      if (boot_probe_rc == 0) {
        boot_begin_ok = bno085.begin_I2C(0x4A, &Wire);
      }
      if (boot_probe_rc == 0 && boot_begin_ok) break;
      delay(200);
    }
    if (boot_probe_rc != 0 || !boot_begin_ok) {
      DO_IMU = false;
    }
  }
  if (DO_IMU) {
    // Configure the BNO085's internal fusion engine to run at 50Hz (20000us period).
    // No I2C traffic occurs until the master initiates a read via getSensorEvent().
    // get_heading() reads on-demand only when Python requests it.
    // (Tried 10Hz to keep the IMU FIFO short - measurably regressed GPS loop
    // performance, possibly because the sensor enters a low-power state between
    // events at lower rates and is slower to respond on I2C.)
    bno085.enableReport(SH2_ARVR_STABILIZED_RV, 20000);
    delay(100); // let the report config take effect before leaving setup()
  }
#endif

  // One failed begin() must not cost the session its position. On
  // 2026-12-01, 3 of 17 real `app start` cycles came up with the receiver
  // ACKing its address and streaming NAV-PVT but not answering the startup
  // poll - for about 20s, after which it answers again. gnss_try_begin()
  // has the best guess at why and what it does about it.
  // So: a couple of quick tries here, then loop() keeps trying every
  // GNSS_RETRY_INTERVAL_MS (gnss_retry_pending) instead of setup() blocking
  // for those 20s or, as before, giving up until the next reboot.
  if (DO_GPS) {
    bool gnss_ok = false;
    for (int attempt = 0; attempt < GNSS_BEGIN_ATTEMPTS && !gnss_ok; attempt++) {
      if (attempt > 0) delay(200);
      gnss_ok = gnss_try_begin();
    }
    if (gnss_ok) {
      gnss_configure();
    } else {
      // Do not while(1) - that would brick the rest of the bot (VESC, IMU)
      // on a single sensor failure. Bridge handlers stay up; GPS reads just
      // return zeros until a retry from loop() succeeds.
      DO_GPS = false;
      gnss_retry_pending = true;
      gnss_last_retry_ms = millis();
    }
  }
}

void loop() {
  unsigned long current_time = millis();
  loop_count++;
  uint32_t loop_start_ms = current_time;

  {
    uint32_t t_imu = millis();
    drain_bno085_events();
    // Calibration commands posted by the Bridge handlers run here, between
    // drains, so SH-2 is only ever called from loop().
    service_imu_command();
    loop_imu_ms += millis() - t_imu;
  }

  // Bench-test hook (see debug_stall_loop()): a deliberate stall outside the
  // IMU drain, where the real slow paths are.
  {
    atomic_val_t stall_ms = atomic_clear(&debug_stall_request_ms);
    if (stall_ms > 0) delay(stall_ms);
  }

  {
    uint32_t t0 = millis();
    refresh_gps_cache();
    uint32_t dt0 = millis() - t0;
    loop_gps_ms += dt0;
    if (dt0 > loop_gps_max_ms) loop_gps_max_ms = dt0;
  }

  refresh_navsat_cache();

  // The receiver failed its startup: keep trying. Each attempt can block
  // loop() for about a second, which is why it is spaced out - the IMU
  // drain and the VESC keepalive both wait on it.
  if (gnss_retry_pending && (millis() - gnss_last_retry_ms) >= GNSS_RETRY_INTERVAL_MS) {
    if (gnss_try_begin()) {
      gnss_configure();
      DO_GPS = true;
      gnss_retry_pending = false;
    }
    gnss_last_retry_ms = millis();
  }

  if (send_keepalive && ((current_time - last_keepalive_time) >= KEEPALIVE_INTERVAL_MS)) {
    // K_NO_WAIT: a busy UART means the Bridge thread is mid-transaction.
    // last_keepalive_time is left alone so the next pass of loop() retries.
    VescUartLock keepalive_lock(K_NO_WAIT);
    if (keepalive_lock.held) {
      if (millis() - last_motor_cmd_ms > MOTOR_CMD_DEADMAN_MS) {
        // Python has gone quiet for longer than a motor command can plausibly
        // be late, so stop renewing the VESCs' dead-man and command zero
        // instead. While tripped, a zero-RPM command every interval both stops
        // the wheels and acts as the keepalive, so the VESCs actively hold zero
        // rather than coasting down a slope. Python's next motor command clears
        // the trip through note_motor_command(). setRPM(0) rather than
        // setCurrent(0) is deliberate: it matches what Python's own stop()
        // sends, since set_speed_m_per_s(0, 0) becomes setRPM(0). Unsigned
        // millis() arithmetic handles the 49-day wrap.
        if (!deadman_tripped) {
          deadman_tripped = true;
          deadman_trip_count++;
        }
        vesc.setRPM(0, 0);
        vesc.setRPM(0, 55);
      } else {
        vesc.sendKeepalive();
        // TODO(scotty): Figure out how to not have this be hardcoded.
        vesc.sendKeepalive(55);
      }
      last_keepalive_time = current_time;
    }
  }

  uint32_t dt = millis() - loop_start_ms;
  loop_body_ms += dt;
  if (dt > loop_body_max_ms) loop_body_max_ms = dt;
}

// Drain any buffered BNO085 events. Called once per loop() iteration so
// that getSensorEvent() has exactly one owner: SHTP is a stream that has to
// be pumped, and a Bridge worker thread reading it concurrently with loop()
// would be a second reader on the same FIFO. get_heading() answers from the
// cache this fills rather than touching the bus at all (see the note there).
//
// This used to be a bus-contention argument as well: the BNO085 shared i2c4
// with the u-blox, so a worker-thread I2C read serialized on the same Zephyr
// mutex as gnss.getPVT() in refresh_gps_cache() and widened the PVT gap.
// Moving the BNO085 to its own bus (i2c2) retired that reason. The
// single-owner reason above is the one that still holds, and it is the one
// to weigh if anyone considers moving this drain out of loop().
static void drain_bno085_events() {
#if USE_BNO085
  if (!DO_IMU) return;
  if (bno085_dead) return;

  // Start the wedge clock on the first loop() iteration, not in setup().
  // Seeding it where the IMU is configured charged the IMU's budget for
  // however long gnss.begin() took afterwards - and a receiver that ACKs
  // its address but won't answer UBX burns >3s in begin() alone, which
  // would latch a perfectly healthy chip as dead before it was ever read.
  if (bno085_last_event_ms == 0) {
    bno085_last_event_ms = millis();
    bno085_last_drain_ms = bno085_last_event_ms;
  }

  // Don't charge the IMU for time loop() spent somewhere else. The wedge
  // clock is meant to measure how long the chip has been polled without
  // answering, but a GNSS begin() retry, a slow Bridge-posted IMU command or
  // any other stall between two drains adds wall time the chip had no chance
  // to answer in. So when the gap since the previous drain is a stall, slide
  // the clock forward by that gap: what counts is the silence that was
  // already there before the stall, plus whatever this drain finds.
  //
  // Only gaps *between* drains are forgiven, never time spent inside one. A
  // wedged chip stalls inside getSensorEvent() on the I2C timeout, and that
  // has to keep counting or a wedge would never latch. A normal-length gap is
  // charged in full, so a chip that fails fast (NACKs rather than stalls)
  // still latches on wall time.
  //
  // This is simpler than a separate "IMU time" counter: there is still one
  // clock, it still reads as "ms since the last event" while loop() runs
  // normally, and the reset and IMU-command paths that restart it keep
  // working unchanged.
  uint32_t now = millis();
  uint32_t away_ms = now - bno085_last_drain_ms;
  if (away_ms > BNO085_LOOP_STALL_MS) {
    uint32_t silent_ms = now - bno085_last_event_ms;
    // silent_ms < away_ms when the clock was restarted after the last drain
    // (a successful IMU command); then there is no silence left to keep.
    bno085_last_event_ms = now - (silent_ms > away_ms ? silent_ms - away_ms : 0);
  }

  // Drain BEFORE deciding the chip is wedged. After a long loop() stall the
  // chip has events waiting, and the old latch-first order declared it dead
  // without ever looking at them. The drain is bounded: it stops at the first
  // getSensorEvent() that returns nothing, so a wedged chip costs exactly one
  // I2C timeout here, and the cap stops a chip that never runs dry.
  for (int n = 0; n < BNO085_MAX_EVENTS_PER_DRAIN && bno085.getSensorEvent(&sensorValue); n++) {
    bno085_total_events++;
    if (sensorValue.sensorId == SH2_ARVR_STABILIZED_RV) {
      float qi = sensorValue.un.arvrStabilizedRV.i;
      float qj = sensorValue.un.arvrStabilizedRV.j;
      float qk = sensorValue.un.arvrStabilizedRV.k;
      float qr = sensorValue.un.arvrStabilizedRV.real;
      float siny_cosp = 2.0f * (qr * qk + qi * qj);
      float cosy_cosp = 1.0f - 2.0f * (qj * qj + qk * qk);
      float yaw_rad = atan2f(siny_cosp, cosy_cosp);
      float enu_deg = yaw_rad * (180.0f / 3.14159265f);
      // Convert from ENU (0°=East, CCW+) to compass heading (0°=North,
      // CW+) to match BNO055 output format.
      float compass_deg = 90.0f - enu_deg;
      if (compass_deg < 0.0f) compass_deg += 360.0f;
      if (compass_deg >= 360.0f) compass_deg -= 360.0f;
      cached_heading_085 = compass_deg;
      bno085_last_event_ms = millis();
      bno085_event_count++;
    }
  }

  // Check for a chip reset BEFORE the wedge latch. A reset (brownout,
  // glitch) stops event delivery until the reports are re-enabled, so a
  // reset that goes unnoticed across a >3s loop() stall would otherwise
  // be latched as permanently dead when one enableReport() recovers it.
  // It goes after the drain because the drain is what reads the chip's
  // reset message and sets the flag.
  if (bno085.wasReset()) {
    bno085.enableReport(SH2_ARVR_STABILIZED_RV, 20000);
    bno085_last_event_ms = millis(); // fresh window for the re-enabled report
  }

  // If the chip has gone silent for several seconds it's effectively
  // wedged, and every getSensorEvent() call from here on can stall on
  // the Zephyr I2C timeout. Skip until the next boot (power-cycle is
  // the only known way to bring the BNO085 back). Only an
  // ARVR_STABILIZED_RV event resets the clock: a chip streaming anything
  // else leaves the robot with no heading, which is just as unusable.
  if (millis() - bno085_last_event_ms > BNO085_WEDGE_MS) {
    bno085_dead = true;
  }
  bno085_last_drain_ms = millis();
#endif
}

// Runs a command posted by run_imu_command(), if there is one. loop() only.
static void service_imu_command() {
#if USE_BNO085
  if (!atomic_cas(&imu_cmd_state, IMU_CMD_POSTED, IMU_CMD_RUNNING)) return;
  int rc = SH2_ERR;
  if (DO_IMU && !bno085_dead) {
    // These wait for the chip's reply with no timeout of their own (see the
    // note above IMU_CMD_IDLE). With SH-2 on one thread the reply is no
    // longer lost to a race, but a chip that wedges mid-command would hold
    // loop() here. That is still better than before: the Bridge thread stays
    // free, so get_gnss_info answers and shows imu_cmd 2 with loop_count
    // frozen.
    if (imu_cmd_kind == IMU_CMD_SAVE_DCD) {
      rc = sh2_saveDcdNow();
    } else {
      rc = sh2_setCalConfig(imu_cmd_arg);
    }
    // The chip answered, so it is alive: restart the wedge clock so a slow
    // command is not latched as a wedge by the next drain.
    if (rc == SH2_OK) bno085_last_event_ms = millis();
  }
  imu_cmd_rc = rc;
  atomic_set(&imu_cmd_state, IMU_CMD_DONE);
  k_sem_give(&imu_cmd_done);
#endif
}

float get_heading() {
#if USE_BNO055
  // Still polls on demand — BNO055 doesn't have an async event queue
  // we can drain from loop().
  sensors_event_t e;
  bno.getEvent(&e, Adafruit_BNO055::VECTOR_EULER);
  float h = e.orientation.x;     // degrees 0..360
  if (h < 0) h += 360.0f;
  if (h >= 360.0f) h -= 360.0f;
  return h;
#elif USE_BNO085
  // Cache-only: loop()'s drain_bno085_events() is the sole owner of
  // bno085.getSensorEvent().
  return cached_heading_085;
#else
  return 0.0f;
#endif
}

// Recompute cached_signal_strength (mean C/N0) from the most recent NAV-SAT
// message, if one has arrived since we last looked. The receiver paces these
// itself at one per 50 nav solutions (see setAutoNAVSATrate in setup), and
// refresh_gps_cache()'s drain is what parses them - so this function reads
// already-parsed RAM and issues no I2C of its own.
void refresh_navsat_cache() {
  if (!DO_GPS) return;
  if (gnss.packetUBXNAVSAT == nullptr) return;
  if (!gnss.packetUBXNAVSAT->moduleQueried) return;

  uint16_t numSvs = gnss.packetUBXNAVSAT->data.header.numSvs;
  float totalCno = 0.0f;
  for (uint16_t i = 0; i < numSvs; ++i) {
    totalCno += gnss.packetUBXNAVSAT->data.blocks[i].cno;
  }
  cached_signal_strength = (numSvs > 0) ? (totalCno / numSvs) : 0.0f;
  gnss.packetUBXNAVSAT->moduleQueried = false; // mark consumed
}

// Drain any pending I2C PVT data and refresh the GPS cache. Called from
// loop(). gnss.getPVT() (with autoPVT+implicitUpdate enabled) calls
// checkUbloxInternal internally, so calling gnss.checkUblox() separately
// here did the same I2C drain twice per loop. loop_getpvt_ms tracks the
// real cost; loop_checkublox_ms stays in the JSON for back-compat but
// will read 0 from now on.
void refresh_gps_cache() {
  // Without this guard a failed gnss.begin() (DO_GPS false) still reaches
  // gnss.getPVT() - and since setAutoPVT() never ran, that takes the
  // explicit-poll branch and blocks up to kUBLOXGNSSDefaultMaxWait
  // (1100ms) per loop() iteration whenever the receiver ACKs its address
  // but doesn't answer UBX. That drops loop() below 1Hz and trips the
  // BNO085 wedge detector, i.e. a GPS failure would take the IMU with it.
  if (!DO_GPS) return;

  uint32_t t0 = millis();
  uint32_t u0 = micros();
  bool fresh = gnss.getPVT();
  uint32_t du = micros() - u0;
  uint32_t t1 = millis();
  loop_getpvt_ms += (t1 - t0);
  if (du > getpvt_us_max) getpvt_us_max = du;

  if (fresh) {
    // Read the library first and publish under gnss_pose_mutex after, so the
    // pose lock is never held across a library call (which can take
    // gnss_lib_mutex) and the two locks never nest.
    double lat = double(gnss.getLatitude()) / 10000000.0;
    double lon = double(gnss.getLongitude()) / 10000000.0;
    double alt = double(gnss.getAltitude()) / 1000.0;
    k_mutex_lock(&gnss_pose_mutex, K_FOREVER);
    cached_latitude = lat;
    cached_longitude = lon;
    cached_altitude = alt;
    pvt_count++;
    k_mutex_unlock(&gnss_pose_mutex);
    cached_fix_type = gnss.getFixType();
    // Pull sat count + horizontal accuracy out of the PVT packet rather
    // than polling NAVSAT/HPPOSECEF separately. These accessors read
    // from the already-parsed cache, so they're free (no extra I2C).
    cached_satellite_count = gnss.getSIV();
    cached_accuracy = gnss.getHorizontalAccEst() / 1000.0f; // mm → m
    hor_acc = cached_accuracy;
    vert_acc = gnss.getVerticalAccEst() / 1000.0f; // mm → m
    // 0 = none, 1 = RTK float, 2 = RTK fixed. getFixType() stays 3 under
    // RTK; this is the only field that says whether corrections took.
    carrier_solution = gnss.getCarrierSolutionType();
    cached_diff_soln = gnss.getDiffSoln();
    cached_pdop = gnss.getPDOP() / 100.0f;
    uint32_t now = millis();
    // Skip the first fresh PVT after boot — pvt_last_ms is still 0 so
    // the "gap" would be the entire boot duration and would clobber the
    // running max.
    if (pvt_last_ms != 0) {
      pvt_gap_last_ms = now - pvt_last_ms;
      if (pvt_gap_last_ms > pvt_gap_max_ms) {
        pvt_gap_max_ms = pvt_gap_last_ms;
      }
    }
    pvt_last_ms = now;
  }
}

// Locked so each answer is a whole double rather than half of two fixes (see
// gnss_pose_mutex). Three separate calls can still straddle a PVT; the "lat" /
// "lon" / "alt" keys in get_gnss_info() are the one-snapshot read.
static double read_pose_value(const double &value) {
  k_mutex_lock(&gnss_pose_mutex, K_FOREVER);
  double v = value;
  k_mutex_unlock(&gnss_pose_mutex);
  return v;
}

double get_latitude() {
  return read_pose_value(cached_latitude);
}

double get_longitude() {
  return read_pose_value(cached_longitude);
}

double get_altitude() {
  return read_pose_value(cached_altitude);
}

uint8_t get_carrier_solution() {
  // 0 = No RTK fix (roughly meter level accuracy), 1 = RTK float (roughly sub 0.3m), 2 = RTK Fixed (sub 5cm accuracy)
  return carrier_solution;
}

float get_gps_horizontal_accuracy() {
  // Horizontal accuracy in meters
  return hor_acc;
}

float get_gps_vertical_accuracy() {
  // Vertical accuracy in meters
  return vert_acc;
}

uint8_t get_mag_calibration_status() {
#if USE_BNO055
  uint8_t sys, gyro, accel, mag;
  bno.getCalibration(&sys, &gyro, &accel, &mag);
  return mag;
#elif USE_BNO085
  // sensorValue is written by loop()'s drain_bno085_events() (get_heading()
  // is cache-only now). This Bridge-thread read of one byte can race a
  // decode, but the worst case is the accuracy of the previous report.
  return sensorValue.status & 0x03;
#else
  return 0;
#endif
}

uint8_t get_sys_calibration_status() {
#if USE_BNO055
  uint8_t sys, gyro, accel, mag;
  bno.getCalibration(&sys, &gyro, &accel, &mag);
  return sys;
#elif USE_BNO085
  // BNO085 doesn't have a direct "system" calibration status;
  // use overall quaternion accuracy as a proxy
  return sensorValue.status & 0x03; // Lower 2 bits = accuracy 0-3
#else
  return 0;
#endif
}

uint8_t get_gyro_calibration_status() {
#if USE_BNO055
  uint8_t sys, gyro, accel, mag;
  bno.getCalibration(&sys, &gyro, &accel, &mag);
  return gyro;
#elif USE_BNO085
  // BNO085 auto-calibrates gyro; report as fully calibrated
  return 3;
#else
  return 0;
#endif
}

uint8_t get_accel_calibration_status() {
#if USE_BNO055
  uint8_t sys, gyro, accel, mag;
  bno.getCalibration(&sys, &gyro, &accel, &mag);
  return accel;
#elif USE_BNO085
  // BNO085 auto-calibrates accel; report as fully calibrated
  return 3;
#else
  return 0;
#endif
}


#if USE_BNO055
// BNO055 manages its own calibration internally and doesn't expose
// runtime config or save-to-flash through its library; stub the endpoints
// so the Bridge contract stays identical across both IMU configs.
bool set_imu_calibration_config(uint8_t mask) { (void)mask; return false; }
bool save_imu_calibration() { return false; }
#elif USE_BNO085
// Bridge thread. Hands the command to loop() and waits for its result; never
// calls SH-2 itself (see the note above IMU_CMD_IDLE). False on failure, on
// timeout, when the IMU is down, or when an earlier command that timed out is
// still running.
static bool run_imu_command(ImuCmdKind kind, uint8_t arg) {
  // No usable chip: answer now rather than wait out the timeout. loop()
  // checks again before running it, in case the chip is latched dead after
  // this.
  if (!DO_IMU || bno085_dead) return false;
  // An earlier call that timed out after loop() picked its command up leaves
  // DONE behind; nobody is waiting for that result any more.
  atomic_cas(&imu_cmd_state, IMU_CMD_DONE, IMU_CMD_IDLE);
  // Still RUNNING from that call: refuse rather than queue behind it.
  if (atomic_get(&imu_cmd_state) != IMU_CMD_IDLE) return false;

  imu_cmd_kind = kind;
  imu_cmd_arg = arg;
  imu_cmd_rc = SH2_ERR;
  k_sem_reset(&imu_cmd_done);  // drop a give left over from a timed-out call
  atomic_set(&imu_cmd_state, IMU_CMD_POSTED);

  if (k_sem_take(&imu_cmd_done, K_MSEC(IMU_CMD_WAIT_MS)) != 0) {
    // Withdraw it if loop() has not started it. If it has, it finishes on
    // its own and the next call clears the DONE.
    atomic_cas(&imu_cmd_state, IMU_CMD_POSTED, IMU_CMD_IDLE);
    return false;
  }
  int rc = imu_cmd_rc;
  atomic_set(&imu_cmd_state, IMU_CMD_IDLE);
  return rc == SH2_OK;
}

bool set_imu_calibration_config(uint8_t mask) {
  // mask bitmask: SH2_CAL_ACCEL=0x01, SH2_CAL_GYRO=0x02, SH2_CAL_MAG=0x04
  // e.g. 0x07 = all enabled, 0x00 = all paused
  return run_imu_command(IMU_CMD_SET_CAL_CONFIG, mask);
}

bool save_imu_calibration() {
  return run_imu_command(IMU_CMD_SAVE_DCD, 0);
}
#else
bool set_imu_calibration_config(uint8_t mask) { (void)mask; return false; }
bool save_imu_calibration() { return false; }
#endif

void set_relay_state(uint8_t relay_number, bool state) {
  digitalWrite(8-relay_number, state);
}

// VESC functions

// One COMM_GET_VALUES round trip for one wheel. True and the tachometer in
// `out` only when the answer really came from that wheel's controller.
//
// VescUart reads the next reply off the UART without first dropping stale
// bytes, and never checks which controller sent it. So a reply that arrives
// after its own request has timed out (100ms) is taken as the answer to the
// NEXT request, which is for the other wheel. From then on every read gets
// the previous read's reply and the wheels stay swapped. Python measures a
// drive from the reading at its start, so a swap that begins in that reading
// offsets the whole drive by half the gap between the two wheels'
// tachometers. Turning in place pushes that gap to tens of meters, so a 0.5m
// manual jog ran away at full speed until its 30s timeout.
//
// Flushing first drops a reply that is already waiting. The id check catches
// one that lands after the flush: the left controller answers as
// LEFT_VESC_CAN_ID, the right one (on the UART) as anything else. A rejected
// read keeps the cached value, like a timeout does.
static bool read_tachometer(uint8_t can_id, long &out) {
  VESC_BRIDGE_LOCK(lock);
  if (!lock.held) return false;
  while (Serial1.available()) Serial1.read();
  if (!vesc.getVescValues(can_id)) {
    vesc_tacho_read_fail_count++;
    return false;
  }
  bool answered_as_left = vesc.data.id == LEFT_VESC_CAN_ID;
  if (answered_as_left != (can_id == LEFT_VESC_CAN_ID)) {
    vesc_tacho_wrong_reply_count++;
    return false;
  }
  out = vesc.data.tachometer;
  return true;
}

long getTachometerReadingLeft() {
  read_tachometer(LEFT_VESC_CAN_ID, tachometer_left);
  return tachometer_left;
}

long getTachometerReadingRight() {
  read_tachometer(0, tachometer_right);
  return tachometer_right;
}

// Called by every Bridge handler that commands a motor. Restarts the
// dead-man clock, clears any trip, and (re)enables the keepalive that loop()
// sends between commands.
static void note_motor_command() {
  last_motor_cmd_ms = millis();
  deadman_tripped = false;
  send_keepalive = true;
}

void setRPM(float rpm, uint8_t canId) {
  note_motor_command();
  VESC_BRIDGE_LOCK(lock);
  if (lock.held) vesc.setRPM(rpm, canId);
}

void setCurrent(float current, uint8_t canId) {
  note_motor_command();
  VESC_BRIDGE_LOCK(lock);
  if (lock.held) vesc.setCurrent(current, canId);
}

void setDuty(float duty, uint8_t canId) {
  note_motor_command();
  VESC_BRIDGE_LOCK(lock);
  if (lock.held) vesc.setDuty(duty, canId);
}

void stop(uint8_t canId) {
  send_keepalive = false;
  VESC_BRIDGE_LOCK(lock);
  if (lock.held) vesc.setDuty(0.0, canId);
}

void sendKeepalive(bool input) {
  send_keepalive = input;
}

static int hex_nibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

// Raw VESC pass-through for the config tool on the Linux side
// (tools/vesc/vesc_tool.py).
//
// Bytes queued by vesc_stage() for the next vesc_txn(). The MCU's RPC layer
// rejects requests over RPCLITE_REQUEST_BUFFER_SIZE (256 bytes in
// Arduino_RPClite 0.4.0), so a long frame such as COMM_SET_MCCONF (~480 bytes,
// ~970 hex chars) is sent as several vesc_stage() calls plus a final
// vesc_txn(), and goes out on the UART in one piece.
static uint8_t vesc_staged[1200];
static size_t vesc_staged_len = 0;

// Appends hex-encoded bytes to the staging buffer and returns its new length.
// An empty string clears it. Returns -1 (and clears it) on bad hex or
// overflow.
int vesc_stage(String hex) {
  size_t n = hex.length() / 2;
  if (n == 0) { vesc_staged_len = 0; return 0; }
  if (vesc_staged_len + n > sizeof(vesc_staged)) { vesc_staged_len = 0; return -1; }
  for (size_t i = 0; i < n; i++) {
    int hi = hex_nibble(hex[2 * i]);
    int lo = hex_nibble(hex[2 * i + 1]);
    if (hi < 0 || lo < 0) { vesc_staged_len = 0; return -1; }
    vesc_staged[vesc_staged_len++] = (uint8_t)(hi << 4 | lo);
  }
  return (int)vesc_staged_len;
}

// Writes the staged bytes plus one already-framed VESC packet (hex) to the
// VESC UART and returns the next complete frame it answers with, hex-encoded.
// An empty request only reads, for replies that take longer than one call
// (a flash write). Returns "" on timeout or bad hex. The caller checks the
// CRC; this only finds the frame boundary (start 2 = 1-byte length, start
// 3 = 2-byte length).
//
// Bridge handlers run one at a time, so this cannot interleave with
// setRPM / getTachometerReading*, and vesc_uart_mutex keeps loop()'s
// keepalive out of a request. Should a frame still get garbled, the VESC
// drops it on its CRC: the tool sees a timeout (and its re-read after a
// config write shows the write did not happen), never a half-applied config.
String vesc_txn(String req_hex, int timeout_ms) {
  static uint8_t buf[1200];
  if (timeout_ms < 0) timeout_ms = 0;
  if (timeout_ms > 4000) timeout_ms = 4000;  // well inside the 10s Bridge timeout

  size_t req_len = req_hex.length() / 2;
  for (size_t i = 0; i < req_len; i++) {
    if (hex_nibble(req_hex[2 * i]) < 0 || hex_nibble(req_hex[2 * i + 1]) < 0) {
      vesc_staged_len = 0;
      return String("");
    }
  }

  size_t got = 0, need = 0;
  bool done = false;
  {
  VESC_BRIDGE_LOCK(lock);
  if (!lock.held) {
    vesc_staged_len = 0;
    return String("");
  }
  if (vesc_staged_len + req_len > 0) {
    while (Serial1.available()) Serial1.read();  // drop stale replies
    Serial1.write(vesc_staged, vesc_staged_len);
    vesc_staged_len = 0;
    for (size_t i = 0; i < req_len; i++) {
      Serial1.write((uint8_t)(hex_nibble(req_hex[2 * i]) << 4 | hex_nibble(req_hex[2 * i + 1])));
    }
  }

  uint32_t t0 = millis();
  while (!done && (millis() - t0) < (uint32_t)timeout_ms) {
    while (Serial1.available() && got < sizeof(buf)) {
      uint8_t b = Serial1.read();
      if (got == 0 && b != 2 && b != 3) continue;  // resync to a start byte
      buf[got++] = b;
      if (got == 2 && buf[0] == 2) need = (size_t)buf[1] + 5;
      if (got == 3 && buf[0] == 3) need = ((size_t)buf[1] << 8 | buf[2]) + 6;
      if (need && got >= need) { done = true; break; }
    }
    if (!done) delay(1);
  }
  }  // releases the UART
  if (!done) return String("");

  static const char HEX_DIGITS[] = "0123456789abcdef";
  String out;
  out.reserve(got * 2 + 1);
  for (size_t i = 0; i < got; i++) {
    out += HEX_DIGITS[buf[i] >> 4];
    out += HEX_DIGITS[buf[i] & 0x0F];
  }
  return out;
}

int send_rtcm_chunk(arduino::msgpack::bin_t<uint8_t> data) {
  uint8_t* raw_data = data.data();
  size_t data_size  = data.size();

  // Prevent overflow
  if (rtcmBytesCollected + data_size > MAX_RTCM_LEN) {
    rtcmBytesCollected = 0;
    return 0;  // signal error
  }

  memcpy(&rtcmBuffer[rtcmBytesCollected], raw_data, data_size);
  rtcmBytesCollected += data_size;

  return rtcmBytesCollected;  // success
}

bool commit_rtcm_message() {
  if (rtcmBytesCollected == 0)
    return false; // nothing to send

  // No receiver to give it to - and loop() may be inside a gnss.begin()
  // retry, which this worker-thread write must not interleave with.
  if (!DO_GPS) {
    rtcmBytesCollected = 0;
    rtcm_commit_fail_count++;
    return false;
  }

  // Timed: the only I2C write left on the worker thread, so the only thing
  // that can still hold the Zephyr bus mutex against loop(). Compare
  // bridge_rtcm_ms against loop_body_ms when pvt_gap_max_ms spikes on site.
  // pushRawData() holds gnss_lib_mutex for the whole push (see
  // UbloxGnssZephyr), so loop()'s getPVT() now waits for it to finish rather
  // than interleaving with it; that wait is part of what this measures.
  uint32_t t0 = millis();
  bool ok = gnss.pushRawData(rtcmBuffer, rtcmBytesCollected);
  uint32_t dt = millis() - t0;
  bridge_rtcm_ms += dt;
  if (dt > bridge_rtcm_max_ms) bridge_rtcm_max_ms = dt;
  rtcm_commit_count++;
  if (!ok) rtcm_commit_fail_count++;

  // Reset on failure too. pushRawData() writes in i2cTransactionSize pieces
  // and a failure can be partial, so retrying the buffer would duplicate
  // bytes the receiver already has and corrupt the frame. Drop it instead:
  // the next epoch is ~1s away, the same leaky-bucket policy the Python
  // queue uses (#80).
  rtcmBytesCollected = 0;
  return ok;
}

// Bridge utilities for sending binary data over the bridge

// RTK status monitoring functions

// All four of these run on the Bridge worker thread, so like get_gnss_info()
// they serve values cached by refresh_gps_cache() rather than calling the
// library. A live getFixType()/getTimeOfWeek()/getSIV() here clears the
// parsed-packet flags and can make loop()'s getPVT() miss a fix; the old
// get_rtk_accuracy() was worse still - NAV-HPPOSECEF is not auto-enabled, so
// it took the explicit-poll branch and could hold the Zephyr I2C mutex for up
// to kUBLOXGNSSDefaultMaxWait (1100ms) against loop().
//
// This is a READ-side invariant, not a file-wide one. commit_rtcm_message()
// deliberately still writes to the bus from this thread via
// gnss.pushRawData(): RTCM has to reach the receiver somehow, and what
// bounds it is process_queue()'s wall-clock budget on the Python side, not
// a cache. Do not "fix" it to match these.

uint8_t get_rtk_status() {
  // Fix type: 0=No Fix, 1=Dead Reckoning, 2=2D, 3=3D, 4=GNSS+DR, 5=Time Only.
  // 4 and 5 are NOT RTK states: the ZED-F9P still reports fixType 3 under RTK.
  // get_carrier_solution() (0=none, 1=RTK float, 2=RTK fixed) is the only
  // field that says whether corrections took.
  return DO_GPS ? cached_fix_type : 0;
}

float get_rtk_accuracy() {
  // Horizontal accuracy in meters, from the PVT packet's hAcc estimate -
  // the same value get_gnss_info() reports as "acc".
  return DO_GPS ? cached_accuracy : 999.0f;
}

uint32_t get_rtk_age() {
  // Seconds since the last fresh PVT. This is deliberately not the old
  // getTimeOfWeek() reading: age of our position data is what callers of a
  // function named get_rtk_age want, not GNSS wall-clock.
  if (!DO_GPS || pvt_last_ms == 0) {
    return 999999;
  }
  return (millis() - pvt_last_ms) / 1000;
}

uint8_t get_satellite_count() {
  // Satellites in view, from the PVT packet.
  return DO_GPS ? cached_satellite_count : 0;
}

float get_signal_strength() {
  // Returns mean C/N0 in dBHz. Bridge handlers run on the worker thread, so
  // this must not touch I2C: a worker-thread getNAVSAT()/getPVT() serialises
  // on the same Zephyr mutex as loop(), and the ones that consume parsed-packet
  // flags can make loop()'s getPVT() miss a fix. refresh_navsat_cache() in
  // loop() is the only writer; this just reports what it computed.
  if (!DO_GPS) {
    return 0.0;
  }
  return cached_signal_strength;
}

String get_gnss_info() {
  // Returns comprehensive GNSS + IMU debugging information as a JSON string.
  //
  // Structure matters here: the GNSS-derived keys degrade to placeholder
  // values when DO_GPS is false, but everything else is still emitted. An
  // early return that skipped the IMU and loop fields on a GPS failure would
  // leave the UI silently rendering stale text in "IMU Age" (its checks are
  // all `!= null` / `=== true`, which an absent key fails), i.e. a dead GPS
  // would take the IMU's diagnostics down with it - the exact coupling the
  // rest of this change removes.
  //
  // It also carries the per-tick pose - lat / lon / alt / heading / mag_cal -
  // which Python's update_position_tracking() otherwise collects with five
  // separate Bridge calls on top of this one. Separate calls can straddle a
  // PVT: at 5Hz a new fix can land between get_latitude and get_longitude,
  // and the position Python builds mixes two fixes (up to ~6cm at cruise).
  // Here lat / lon / alt and pvt_count are copied out under gnss_pose_mutex
  // in one go, so they are always one fix. It also takes the tick from six
  // Bridge round-trips to one, and each round-trip costs Arduino time.
  //
  // This is purely additive: get_latitude / get_longitude / get_altitude /
  // get_heading / get_mag_calibration_status all still exist and are still
  // registered on the Bridge, so a Python build that predates this keeps
  // working unchanged. The values below are produced by calling those same
  // handlers (or reading the same caches they read), so the two paths cannot
  // disagree.
  k_mutex_lock(&gnss_pose_mutex, K_FOREVER);
  double pose_lat = cached_latitude;
  double pose_lon = cached_longitude;
  double pose_alt = cached_altitude;
  uint32_t pose_pvt_count = pvt_count;
  k_mutex_unlock(&gnss_pose_mutex);

  String info = "{";

  if (DO_GPS) {
    info += "\"fix_t\":" + String(cached_fix_type) + ",";
    info += "\"sat_c\":" + String(cached_satellite_count) + ",";
    info += "\"sat_s\":" + String(cached_signal_strength, 1) + ",";
    info += "\"acc\":" + String(cached_accuracy, 4) + ",";
    info += "\"carr\":" + String(carrier_solution) + ",";
    info += "\"diff\":" + String(cached_diff_soln ? "true" : "false") + ",";
    info += "\"pdop\":" + String(cached_pdop, 2) + ",";
    info += "\"hdop\":0.0,"; // HDOP method not available in this version
    info += "\"vdop\":0.0,"; // VDOP method not available in this version
    // The snapshot taken above, from the same caches get_latitude() /
    // get_longitude() / get_altitude() return. 7 decimals of degree is
    // ~11mm, the receiver's own 1e-7 deg resolution; 3 decimals of altitude
    // is 1mm.
    info += "\"lat\":" + String(pose_lat, 7) + ",";
    info += "\"lon\":" + String(pose_lon, 7) + ",";
    info += "\"alt\":" + String(pose_alt, 3) + ",";
  } else {
    info += "\"fix_t\":0,";
    info += "\"sat_c\":0,";
    info += "\"sat_s\":0.0,";
    info += "\"acc\":999.0,";
    info += "\"carr\":0,";
    info += "\"diff\":false,";
    info += "\"pdop\":99.9,";
    info += "\"hdop\":99.9,";
    info += "\"vdop\":99.9,";
    // Not 999.0-style "no data" sentinels: with DO_GPS false
    // refresh_gps_cache() returns early, the caches are never written, and
    // get_latitude() / get_longitude() / get_altitude() return exactly these
    // zeros. Matching them is what lets Python read either source.
    info += "\"lat\":0.0,";
    info += "\"lon\":0.0,";
    info += "\"alt\":0.0,";
  }

  // Called rather than reimplemented, so these cannot drift from what the
  // individual get_heading / get_mag_calibration_status handlers return. Both
  // are cache reads (see the note on get_heading), so neither touches a bus
  // from this Bridge handler. They sit out here rather than in the branches
  // above because the IMU does not care whether DO_GPS is set.
  info += "\"heading\":" + String(get_heading(), 2) + ",";
  info += "\"mag_cal\":" + String(get_mag_calibration_status()) + ",";
  info += "\"do_gps\":" + String(DO_GPS ? "true" : "false") + ",";
  // From the snapshot, so it numbers the fix lat / lon / alt came from.
  info += "\"pvt_count\":" + String(pose_pvt_count) + ",";
  info += "\"loop_count\":" + String(loop_count) + ",";
  info += "\"loop_body_ms\":" + String(loop_body_ms) + ",";
  info += "\"loop_body_max_ms\":" + String(loop_body_max_ms) + ",";
  info += "\"loop_gps_ms\":" + String(loop_gps_ms) + ",";
  info += "\"loop_gps_max_ms\":" + String(loop_gps_max_ms) + ",";
  info += "\"loop_checkublox_ms\":" + String(loop_checkublox_ms) + ",";
  info += "\"loop_getpvt_ms\":" + String(loop_getpvt_ms) + ",";
  info += "\"getpvt_us_max\":" + String(getpvt_us_max) + ",";
  info += "\"bridge_preflight_rounds\":" + String(bridge_preflight_rounds) + ",";
  info += "\"i2c2_recovery_clocks\":" + String(i2c2_recovery_clocks) + ",";
  info += "\"boot_begin_attempts\":" + String(boot_begin_attempts) + ",";
  info += "\"gnss_begin_attempts\":" + String(gnss_begin_attempts) + ",";
  k_mutex_lock(&gnss_log_mutex, K_FOREVER);
  info += "\"gnss_begin_log\":\"" + gnss_begin_log + "\",";
  k_mutex_unlock(&gnss_log_mutex);
  info += "\"loop_imu_ms\":" + String(loop_imu_ms) + ",";
  info += "\"bridge_rtcm_ms\":" + String(bridge_rtcm_ms) + ",";
  info += "\"bridge_rtcm_max_ms\":" + String(bridge_rtcm_max_ms) + ",";
  info += "\"rtcm_commit_count\":" + String(rtcm_commit_count) + ",";
  info += "\"rtcm_commit_fail_count\":" + String(rtcm_commit_fail_count) + ",";
  info += "\"nav_freq\":" + String(configured_nav_freq) + ",";
  info += "\"pvt_gap_last_ms\":" + String(pvt_gap_last_ms) + ",";
  info += "\"pvt_gap_max_ms\":" + String(pvt_gap_max_ms) + ",";
  // Motor-command dead-man. tripped is the live state; trip_count is
  // monotonic since boot, so Python can spot a trip that has already been
  // cleared by the next command. A count that rises during normal driving
  // means Python's control loop is stalling, not that the sketch is wrong.
  info += "\"deadman_tripped\":" + String(deadman_tripped ? "true" : "false") + ",";
  info += "\"deadman_trip_count\":" + String(deadman_trip_count) + ",";
  // Tachometer reads that failed (timeout / bad CRC) or were answered by
  // the other wheel's controller. Either one keeps the last good reading.
  info += "\"vesc_tacho_fail_count\":" + String(vesc_tacho_read_fail_count) + ",";
  info += "\"vesc_tacho_wrong_count\":" + String(vesc_tacho_wrong_reply_count) + ",";
  // Bridge-side VESC calls that gave up waiting for the UART lock.
  info += "\"vesc_lock_timeout_count\":" + String(vesc_lock_timeout_count) + ",";
  // Age fields grow when a sensor goes silent, unlike pvt_count / the gap
  // counters which freeze at their last healthy value. Zero before the
  // first reading rather than reporting the whole uptime as "age" - but
  // that makes "never started" look like "just updated", so each sensor's
  // state is reported explicitly alongside it rather than inferred from
  // the number. do_imu false = never came up (probe or begin_I2C failed);
  // imu_dead = came up, then wedged and got latched off.
  info += "\"pvt_age_ms\":" + String(pvt_last_ms == 0 ? 0 : millis() - pvt_last_ms) + ",";
  info += "\"do_imu\":" + String(DO_IMU ? "true" : "false") + ",";
  info += "\"imu_dead\":" + String(bno085_dead ? "true" : "false") + ",";
  // Silence the wedge latch is measuring: wall time since the last event,
  // except that drain_bno085_events() takes loop() stalls back out of it on
  // its next pass (so it can read high mid-stall, then drop).
  info += "\"imu_since_last_event_ms\":" + String(bno085_last_event_ms == 0 ? 0 : millis() - bno085_last_event_ms) + ",";
  info += "\"imu_event_count\":" + String(bno085_event_count) + ",";
  info += "\"imu_total_events\":" + String(bno085_total_events) + ",";
  // 0 idle, 1 posted, 2 running, 3 done. 2 with loop_count frozen means
  // loop() is stuck inside an SH-2 command waiting for a reply (see
  // service_imu_command()).
  info += "\"imu_cmd\":" + String((int)atomic_get(&imu_cmd_state)) + ",";
  info += "\"boot_probe_rc\":" + String(boot_probe_rc) + ",";
  info += "\"boot_begin_ok\":" + String(boot_begin_ok ? "true" : "false");
  info += "}";
  return info;
}

String get_gnss_debug() {
  // Returns diagnostic information about GNSS state
  String debug = "{";
  if (!DO_GPS) {
    debug += "\"navsat_packet_available\":false,";
    debug += "\"navsat_num_svs\":0,";
    debug += "\"navsat_version\":0,";
    debug += "\"fix_type\":0,";
    debug += "\"pvt_available\":false,";
    debug += "\"navsat_available\":false";
    debug += "}";
    return debug;
  }
  
  debug += "\"navsat_packet_available\":" + String(gnss.packetUBXNAVSAT != nullptr ? "true" : "false") + ",";
  
  if (gnss.packetUBXNAVSAT != nullptr) {
    debug += "\"navsat_num_svs\":" + String(gnss.packetUBXNAVSAT->data.header.numSvs) + ",";
    debug += "\"navsat_version\":" + String(gnss.packetUBXNAVSAT->data.header.version) + ",";
  } else {
    debug += "\"navsat_num_svs\":0,";
    debug += "\"navsat_version\":0,";
  }
  
  // Cached values only - see the note in get_signal_strength(). This handler
  // is currently unused from Python, but it is a Bridge endpoint, so leaving
  // live I2C calls in it would reintroduce the worker-thread contention the
  // rest of this change removes the moment anyone wires it up.
  debug += "\"fix_type\":" + String(cached_fix_type) + ",";
  debug += "\"pvt_available\":" + String(pvt_count > 0 ? "true" : "false") + ",";
  debug += "\"navsat_available\":" + String(cached_signal_strength > 0.0f ? "true" : "false");
  debug += "}";
  return debug;
}