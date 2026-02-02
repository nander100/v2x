import socket
import numpy as np
import time
import threading
from collections import deque

def udp_lidar_receiver(receive_port=5005, send_port=5006, timeout_seconds=1.0):
    receive_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receive_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8*1024*1024)  # Larger buffer
    receive_sock.bind(("0.0.0.0", receive_port))
    receive_sock.settimeout(None)

    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    send_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4*1024*1024)

    print(f"Listening for LiDAR data on port {receive_port}")
    print("Waiting for first packet...\n")

    # Wait for first packet
    data, addr = receive_sock.recvfrom(65535)
    sender_addr = (addr[0], send_port)
    print(f"Connected to sender: {addr[0]}:{addr[1]}")
    print("Starting capture...\n")

    full_data = np.frombuffer(data, dtype=np.float32)
    first_seq = int(full_data[0])

    # Thread-safe ACK queue for non-blocking ACK sending
    ack_queue = deque()
    running = [True]

    def ack_sender_thread():
        """Dedicated thread to send ACKs without blocking receive"""
        while running[0]:
            try:
                # Drain and send all queued ACKs
                while ack_queue:
                    seq_num = ack_queue.popleft()
                    ack = np.array([seq_num], dtype=np.int32)
                    send_sock.sendto(ack.tobytes(), sender_addr)
            except Exception:
                pass
            time.sleep(0.0001)  # 0.1ms sleep for faster ACK response

    # Start ACK sender thread
    ack_thread = threading.Thread(target=ack_sender_thread, daemon=True)
    ack_thread.start()

    # Queue first ACK
    ack_queue.append(first_seq)

    start_time = time.time()
    receive_sock.settimeout(timeout_seconds)

    received_seqs = {first_seq}
    last_seq = first_seq
    last_print = 0
    duplicate_count = 0

    try:
        while True:
            try:
                data, addr = receive_sock.recvfrom(65535)

                full_data = np.frombuffer(data, dtype=np.float32)
                seq_num = int(full_data[0])

                # Always queue ACK (even for duplicates - sender may have retransmitted)
                ack_queue.append(seq_num)

                # Only count if not duplicate
                if seq_num not in received_seqs:
                    received_seqs.add(seq_num)
                    if seq_num > last_seq:
                        last_seq = seq_num
                else:
                    duplicate_count += 1

                # Print once per second
                elapsed = time.time() - start_time
                if int(elapsed) > last_print:
                    last_print = int(elapsed)
                    expected = last_seq - first_seq + 1
                    received = len(received_seqs)
                    missed = expected - received
                    fps = received / elapsed
                    loss_pct = (missed / expected) * 100 if expected > 0 else 0
                    print(f"Time: {elapsed:.1f}s | Received: {received} | "
                          f"FPS: {fps:.1f} | Missed: {missed} | Loss: {loss_pct:.1f}% | Dups: {duplicate_count}")

            except socket.timeout:
                print(f"\nNo packets for {timeout_seconds}s. Stopping...")
                break

    except KeyboardInterrupt:
        print("\nStopped by user")
    
    # Stop ACK thread
    running[0] = False
    time.sleep(0.1)

    total_time = time.time() - start_time
    receive_sock.close()
    send_sock.close()

    # Calculate final stats
    expected_total = last_seq - first_seq + 1
    received_total = len(received_seqs)
    missed_total = expected_total - received_total

    # Find missed sequence numbers
    all_seqs = set(range(first_seq, last_seq + 1))
    missed_seqs = sorted(all_seqs - received_seqs)

    print(f"\n{'='*60}")
    print(f"Receiver Summary:")
    print(f"{'='*60}")
    print(f"Duration:           {total_time:.2f} seconds")
    print(f"Expected frames:    {expected_total}")
    print(f"Frames received:    {received_total}")
    print(f"Frames missed:      {missed_total}")
    print(f"Duplicates:         {duplicate_count}")
    print(f"Success rate:       {(received_total/expected_total)*100:.2f}%")
    print(f"Actual FPS:         {received_total/(total_time-timeout_seconds):.2f}")

    if missed_seqs:
        print(f"\nMissed sequence numbers (first 20): {missed_seqs[:20]}")
    print(f"{'='*60}")

if __name__ == "__main__":
    udp_lidar_receiver()