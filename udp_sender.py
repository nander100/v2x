import socket
import numpy as np
import time

def udp_lidar_sender(laptop_ip, send_port=5005, receive_port=5006, duration_seconds=10):
    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receive_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    
    send_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2*1024*1024)
    receive_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2*1024*1024)
    
    receive_sock.bind(("0.0.0.0", receive_port))
    receive_sock.settimeout(0.001)
    
    print(f"Streaming LiDAR data to {laptop_ip}:{send_port} at 30Hz")
    print(f"Duration: {duration_seconds} seconds\n")
    
    frame_count = 0
    acks_received = 0
    sent_times = {}  # Track when each frame was sent
    latencies = []
    start_time = time.time()
    
    frame_time = 1/30
    next_frame_time = start_time
    last_print = 0
    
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
                
                send_time = time.time()
                send_sock.sendto(data_with_seq.tobytes(), (laptop_ip, send_port))
                sent_times[frame_count] = send_time
                frame_count += 1
                next_frame_time += frame_time
            
            # Check for ACKs (non-blocking)
            try:
                ack_data, _ = receive_sock.recvfrom(1024)
                receive_time = time.time()
                ack_seq = np.frombuffer(ack_data, dtype=np.int32)[0]
                
                # Calculate RTT if we know when this frame was sent
                if ack_seq in sent_times:
                    rtt = (receive_time - sent_times[ack_seq]) * 1000  # ms
                    one_way_latency = rtt / 2
                    latencies.append(one_way_latency)
                    del sent_times[ack_seq]  # Clean up
                
                acks_received += 1
            except socket.timeout:
                pass
            
            # Clean up old sent_times (older than 2 seconds)
            current_time = time.time()
            old_seqs = [seq for seq, t in sent_times.items() if (current_time - t) > 2.0]
            for seq in old_seqs:
                del sent_times[seq]
            
            # Print once per second
            elapsed = current_time - start_time
            if int(elapsed) > last_print and frame_count > 0:
                last_print = int(elapsed)
                ack_rate = (acks_received / frame_count) * 100
                avg_latency = np.mean(latencies[-30:]) if latencies else 0
                print(f"Time: {elapsed:.1f}s | Sent: {frame_count} | ACKs: {acks_received} | "
                      f"Rate: {ack_rate:.1f}% | Latency: {avg_latency:.2f}ms")
    
    except KeyboardInterrupt:
        print("\nStopped by user")
    
    total_time = time.time() - start_time
    send_sock.close()
    receive_sock.close()
    
    print(f"\n{'='*60}")
    print(f"Sender Summary:")
    print(f"{'='*60}")
    print(f"Duration:        {total_time:.2f} seconds")
    print(f"Frames sent:     {frame_count}")
    print(f"ACKs received:   {acks_received}")
    print(f"Success rate:    {(acks_received/frame_count)*100:.2f}%")
    print(f"Actual FPS:      {frame_count/total_time:.2f}")
    
    if latencies:
        print(f"\nLatency Stats:")
        print(f"  Mean:    {np.mean(latencies):.2f} ms")
        print(f"  Median:  {np.median(latencies):.2f} ms")
        print(f"  Min:     {np.min(latencies):.2f} ms")
        print(f"  Max:     {np.max(latencies):.2f} ms")
        print(f"  P95:     {np.percentile(latencies, 95):.2f} ms")
        print(f"  P99:     {np.percentile(latencies, 99):.2f} ms")
    print(f"{'='*60}")
    
    np.save('udp_latencies.npy', latencies)

if __name__ == "__main__":
    udp_lidar_sender("10.13.212.147", duration_seconds=500)