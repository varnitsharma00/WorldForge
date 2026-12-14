/**
 * Minimal WebRTC client helper.
 * A backend signaling service is required to exchange SDP offers/answers and ICE candidates.
 * Configure VITE_WEBRTC_SIGNAL_URL and coordinate the message schema with the backend team.
 */
export class WorldForgeWebRTC {
  constructor({ onState = () => {}, onStats = () => {}, onRemoteStream = () => {} } = {}) {
    this.onState = onState;
    this.onStats = onStats;
    this.onRemoteStream = onRemoteStream;
    this.peer = null;
    this.socket = null;
    this.localStream = null;
    this.statsTimer = null;
  }

  async connect(localVideoElement) {
    const signalUrl = import.meta.env.VITE_WEBRTC_SIGNAL_URL;
    if (!signalUrl) throw new Error("WebRTC signaling URL is not configured by the backend team.");

    this.onState("requesting-permission");
    this.localStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
    if (localVideoElement) {
      localVideoElement.srcObject = this.localStream;
      localVideoElement.muted = true;
      await localVideoElement.play().catch(() => {});
    }

    this.peer = new RTCPeerConnection({
      iceServers: [{ urls: "stun:stun.l.google.com:19302" }]
    });
    this.localStream.getTracks().forEach(track => this.peer.addTrack(track, this.localStream));
    this.peer.ontrack = event => this.onRemoteStream(event.streams[0]);
    this.peer.onconnectionstatechange = () => this.onState(this.peer.connectionState);
    this.peer.onicecandidate = event => {
      if (event.candidate && this.socket?.readyState === WebSocket.OPEN) {
        this.socket.send(JSON.stringify({ type: "ice-candidate", candidate: event.candidate }));
      }
    };

    this.socket = new WebSocket(signalUrl);
    await new Promise((resolve, reject) => {
      this.socket.onopen = resolve;
      this.socket.onerror = () => reject(new Error("Could not connect to the signaling server."));
    });
    this.socket.onmessage = async event => {
      const message = JSON.parse(event.data);
      if (message.type === "answer" && message.answer) {
        await this.peer.setRemoteDescription(message.answer);
      } else if (message.type === "ice-candidate" && message.candidate) {
        await this.peer.addIceCandidate(message.candidate);
      }
    };

    const offer = await this.peer.createOffer();
    await this.peer.setLocalDescription(offer);
    this.socket.send(JSON.stringify({ type: "offer", offer }));
    this.onState("connecting");

    this.statsTimer = setInterval(async () => {
      if (!this.peer) return;
      const stats = await this.peer.getStats();
      let roundTripMs = null;
      stats.forEach(report => {
        if (report.type === "candidate-pair" && report.state === "succeeded" && report.currentRoundTripTime != null) {
          roundTripMs = Math.round(report.currentRoundTripTime * 1000);
        }
      });
      this.onStats({ latencyMs: roundTripMs });
    }, 2000);
  }

  sendControls(keys) {
    if (this.socket?.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify({ type: "controls", keys }));
    }
  }

  disconnect() {
    if (this.statsTimer) clearInterval(this.statsTimer);
    this.localStream?.getTracks().forEach(track => track.stop());
    this.peer?.close();
    this.socket?.close();
    this.peer = null;
    this.socket = null;
    this.localStream = null;
    this.onState("disconnected");
  }
}