import { FilesetResolver, PoseLandmarker } from "@mediapipe/tasks-vision";
import { Landmark } from "../types";

let poseLandmarker: PoseLandmarker | null = null;

// Initialize MediaPipe Pose
export const initPoseLandmarker = async () => {
  if (poseLandmarker) return poseLandmarker;

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  
  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: {
      // Updated to use the correct 'full' model path to avoid 404
      modelAssetPath: `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task`,
      delegate: "GPU"
    },
    runningMode: "IMAGE",
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  return poseLandmarker;
};

// Extract relevant upper body landmarks for assembly tasks
// We focus on: Shoulders (11, 12), Elbows (13, 14), Wrists (15, 16)
const RELEVANT_INDICES = [11, 12, 13, 14, 15, 16];

export const detectPose = async (imageSrc: string): Promise<Landmark[] | null> => {
  if (!poseLandmarker) await initPoseLandmarker();
  
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (!poseLandmarker) return resolve(null);
      
      const result = poseLandmarker.detect(img);
      if (result.landmarks && result.landmarks.length > 0) {
        // Return only the first detected person
        resolve(result.landmarks[0] as Landmark[]);
      } else {
        resolve(null);
      }
    };
    img.onerror = () => {
        console.error("Failed to load image for pose detection");
        resolve(null);
    }
    img.src = imageSrc;
  });
};

// Normalize landmarks to be invariant to scale and translation
// 1. Center around midpoint of shoulders
// 2. Scale by shoulder width
export const normalizeLandmarks = (landmarks: Landmark[]): Landmark[] | null => {
  const leftShoulder = landmarks[11];
  const rightShoulder = landmarks[12];

  if (!leftShoulder || !rightShoulder) return null;

  // Calculate Shoulder Midpoint
  const midX = (leftShoulder.x + rightShoulder.x) / 2;
  const midY = (leftShoulder.y + rightShoulder.y) / 2;
  const midZ = (leftShoulder.z + rightShoulder.z) / 2;

  // Calculate Shoulder Width (Euclidean distance)
  const width = Math.sqrt(
    Math.pow(leftShoulder.x - rightShoulder.x, 2) +
    Math.pow(leftShoulder.y - rightShoulder.y, 2) +
    Math.pow(leftShoulder.z - rightShoulder.z, 2)
  );

  if (width === 0) return null;

  // Normalize relevant points
  const normalized: Landmark[] = [];
  
  for (const idx of RELEVANT_INDICES) {
    const lm = landmarks[idx];
    if (!lm) return null;

    normalized.push({
      x: (lm.x - midX) / width,
      y: (lm.y - midY) / width,
      z: (lm.z - midZ) / width, // Normalize Z as well, though less reliable in 2D inputs
      visibility: lm.visibility
    });
  }

  return normalized;
};

// Calculate Euclidean distance between two normalized pose vectors
export const calculatePoseDistance = (poseA: Landmark[], poseB: Landmark[]): number => {
  if (poseA.length !== poseB.length) return Infinity;

  let totalDist = 0;
  for (let i = 0; i < poseA.length; i++) {
    const dist = Math.sqrt(
      Math.pow(poseA[i].x - poseB[i].x, 2) +
      Math.pow(poseA[i].y - poseB[i].y, 2) +
      Math.pow(poseA[i].z - poseB[i].z, 2)
    );
    totalDist += dist;
  }

  // Average distance across keypoints
  return totalDist / poseA.length;
};