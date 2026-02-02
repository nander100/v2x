import socket
import numpy as np
import time
import threading
from collections import deque

def udp_lidar_sender(laptop_ip, send_port=5005, receive_port=5006, duration_seconds=10, max_retries=3):
    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receive_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    # Larger buffers for better throughput
    send_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4*1024*1024)
    receive_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4*1024*1024)

    receive_sock.bind(("0.0.0.0", receive_port))
    receive_sock.settimeout(0.1)  # Longer timeout for ACK thread

    print(f"Streaming LiDAR data to {laptop_ip}:{send_port} at 30Hz")
    print(f"Duration: {duration_seconds} seconds")
    print(f"Retransmission enabled: max {max_retries} retries\n")

    # Shared state with thread-safe access
    lock = threading.Lock()
    acks_received = [0]
    latencies = []
    acked_seqs = set()  # Track which sequences have been acknowledged
    running = [True]

    # Track unacked frames: {seq: (data, original_send_time, last_send_time, retry_count)}
    pending_frames = {}
    retransmit_count = [0]

    def ack_receiver_thread():
        """Dedicated thread to continuously receive and process ACKs"""
        while running[0]:
            try:
                # Drain all available ACKs
                while True:
                    try:
                        receive_sock.settimeout(0.0005)  # 0.5ms poll
                        ack_data, _ = receive_sock.recvfrom(1024)
                        receive_time = time.time()
                        ack_seq = np.frombuffer(ack_data, dtype=np.int32)[0]

                        with lock:
                            if ack_seq not in acked_seqs:
                                acked_seqs.add(ack_seq)
                                acks_received[0] += 1

                                # Calculate latency from original send time
                                if ack_seq in pending_frames:
                                    _, orig_time, _, _ = pending_frames[ack_seq]
                                    rtt = (receive_time - orig_time) * 1000
                                    if rtt > 0:  # Sanity check
                                        latencies.append(rtt / 2)
                                    del pending_frames[ack_seq]
                    except socket.timeout:
                        break  # No more ACKs available right now
            except Exception:
                pass
            time.sleep(0.0005)  # 0.5ms sleep before next drain cycle

    # Start ACK receiver thread
    ack_thread = threading.Thread(target=ack_receiver_thread, daemon=True)
    ack_thread.start()

    frame_count = 0
    start_time = time.time()
    frame_time = 1/30
    next_frame_time = start_time
    last_print = 0
    retransmit_timeout = 0.015  # 15ms before retransmit

    try:
        while (time.time() - start_time) < duration_seconds:
            current_time = time.time()

            # Send new frame if it's time
            if current_time >= next_frame_time:
                lidar_data = np.random.rand(1080, 1).astype(np.float32)
                data_with_seq = np.concatenate([
                    np.array([frame_count], dtype=np.float32),
                    lidar_data.flatten()
                ])
                data_bytes = data_with_seq.tobytes()

                send_time = time.time()
                send_sock.sendto(data_bytes, (laptop_ip, send_port))

                with lock:
                    pending_frames[frame_count] = (data_bytes, send_time, send_time, 0)

                frame_count += 1
                next_frame_time += frame_time

            # Check for frames that need retransmission
            with lock:
                frames_to_retransmit = []
                for seq, (data, orig_time, last_time, retries) in list(pending_frames.items()):
                    if current_time - last_time > retransmit_timeout and retries < max_retries:
                        frames_to_retransmit.append((seq, data, orig_time, retries))

                for seq, data, orig_time, retries in frames_to_retransmit:
                    send_sock.sendto(data, (laptop_ip, send_port))
                    pending_frames[seq] = (data, orig_time, current_time, retries + 1)
                    retransmit_count[0] += 1

                # Clean up frames that exceeded max retries
                old_seqs = [seq for seq, (_, _, t, r) in pending_frames.items()
                           if r >= max_retries and (current_time - t) > 0.5]
                for seq in old_seqs:
                    del pending_frames[seq]

            # Print once per second
            elapsed = current_time - start_time
            if int(elapsed) > last_print and frame_count > 0:
                last_print = int(elapsed)
                with lock:
                    ack_rate = (acks_received[0] / frame_count) * 100
                    avg_latency = np.mean(latencies[-30:]) if latencies else 0
                    pending = len(pending_frames)
                print(f"Time: {elapsed:.1f}s | Sent: {frame_count} | ACKs: {acks_received[0]} | "
                      f"Rate: {ack_rate:.1f}% | Latency: {avg_latency:.2f}ms | Pending: {pending} | Retx: {retransmit_count[0]}")
    
    except KeyboardInterrupt:
        print("\nStopped by user")

    # Stop ACK thread
    running[0] = False
    time.sleep(0.2)  # Let ACK thread finish processing

    total_time = time.time() - start_time
    send_sock.close()
    receive_sock.close()

    with lock:
        final_acks = acks_received[0]
        final_latencies = latencies.copy()

    print(f"\n{'='*60}")
    print(f"Sender Summary:")
    print(f"{'='*60}")
    print(f"Duration:        {total_time:.2f} seconds")
    print(f"Frames sent:     {frame_count}")
    print(f"ACKs received:   {final_acks}")
    print(f"Retransmissions: {retransmit_count[0]}")
    print(f"Success rate:    {(final_acks/frame_count)*100:.2f}%")
    print(f"Actual FPS:      {frame_count/total_time:.2f}")

    if final_latencies:
        print(f"\nLatency Stats:")
        print(f"  Mean:    {np.mean(final_latencies):.2f} ms")
        print(f"  Median:  {np.median(final_latencies):.2f} ms")
        print(f"  Min:     {np.min(final_latencies):.2f} ms")
        print(f"  Max:     {np.max(final_latencies):.2f} ms")
        print(f"  P95:     {np.percentile(final_latencies, 95):.2f} ms")
        print(f"  P99:     {np.percentile(final_latencies, 99):.2f} ms")
    print(f"{'='*60}")

    np.save('udp_latencies.npy', final_latencies)

if __name__ == "__main__":
    udp_lidar_sender("10.13.212.147", duration_seconds=500)