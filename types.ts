export interface Landmark {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export interface ProcessingConfig {
  confidenceThreshold: number; // 0.0 to 1.0
  maxDistanceThreshold: number; // Geometric distance limit
}

export type CategoryStatus = 'unprocessed' | 'processing' | 'classified' | 'no_person' | 'uncertain';

export interface ImageFile {
  id: string;
  file: File;
  previewUrl: string;
  status: CategoryStatus;
  assignedCategory?: string; // ID of the reference image
  distance?: number; // The calculated distance
  geminiAnalysis?: string; // If processed by Gemini
}

export interface ReferenceImage {
  id: string;
  name: string; // e.g., "1.1", "1.2"
  file: File;
  previewUrl: string;
  landmarks?: Landmark[]; // Pre-calculated normalized landmarks
}

export interface AppState {
  step: 'setup' | 'upload' | 'processing' | 'results';
  config: ProcessingConfig;
  references: ReferenceImage[];
  dataset: ImageFile[];
  isProcessing: boolean;
  progress: number;
}