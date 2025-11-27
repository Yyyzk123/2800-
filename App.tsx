import React, { useState, useEffect } from 'react';
import JSZip from 'jszip';
import { Upload, Play, Settings, CheckCircle, AlertTriangle, UserX, FileImage, Download, BrainCircuit, X, ImagePlus, ChevronRight, Loader } from 'lucide-react';
import { GoogleGenAI } from "@google/genai";

// Local imports
import { AppState, ImageFile, ReferenceImage, ProcessingConfig } from './types';
import { initPoseLandmarker, detectPose, normalizeLandmarks, calculatePoseDistance } from './services/poseService';

const DEFAULT_CONFIG: ProcessingConfig = {
  confidenceThreshold: 0.5,
  maxDistanceThreshold: 0.45, // Sensitivity for geometric matching
};

const App: React.FC = () => {
  const [state, setState] = useState<AppState>({
    step: 'setup',
    config: DEFAULT_CONFIG,
    references: [],
    dataset: [],
    isProcessing: false,
    progress: 0,
  });

  const [analyzingId, setAnalyzingId] = useState<string | null>(null);
  const [isZipping, setIsZipping] = useState(false);

  // Initialize MediaPipe on load
  useEffect(() => {
    initPoseLandmarker().catch(console.error);
  }, []);

  // --- Handlers ---

  const handleConfigChange = (key: keyof ProcessingConfig, value: number) => {
    setState(prev => ({ ...prev, config: { ...prev.config, [key]: value } }));
  };

  const handleReferenceUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      const newRefs: ReferenceImage[] = [];
      // Explicitly cast to File[] to avoid 'unknown' type errors
      const files = Array.from(e.target.files) as File[];
      for (const file of files) {
        newRefs.push({
          id: Math.random().toString(36).substr(2, 9),
          name: file.name.split('.')[0], // Default name
          file,
          previewUrl: URL.createObjectURL(file),
        });
      }
      setState(prev => ({ ...prev, references: [...prev.references, ...newRefs] }));
    }
  };

  const handleUpdateRefName = (id: string, newName: string) => {
    setState(prev => ({
      ...prev,
      references: prev.references.map(r => r.id === id ? { ...r, name: newName } : r)
    }));
  };

  const handleRemoveRef = (id: string) => {
    setState(prev => ({
      ...prev,
      references: prev.references.filter(r => r.id !== id)
    }));
  };

  const handleDatasetUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      // Explicitly cast to File[] to avoid 'unknown' type errors
      const newFiles: ImageFile[] = (Array.from(e.target.files) as File[]).map(file => ({
        id: Math.random().toString(36).substr(2, 9),
        file,
        previewUrl: URL.createObjectURL(file),
        status: 'unprocessed'
      }));
      setState(prev => ({ ...prev, dataset: [...prev.dataset, ...newFiles] }));
    }
  };

  const runClassification = async () => {
    if (state.references.length === 0) {
      alert("Please add at least one reference image (SOP).");
      return;
    }

    setState(prev => ({ ...prev, step: 'processing', isProcessing: true, progress: 0 }));

    // 1. Pre-process Reference Images
    const processedRefs = await Promise.all(state.references.map(async (ref) => {
      const landmarks = await detectPose(ref.previewUrl);
      if (!landmarks) {
        console.warn(`Could not detect pose in reference: ${ref.name}`);
        return { ...ref, landmarks: undefined };
      }
      const normalized = normalizeLandmarks(landmarks);
      return { ...ref, landmarks: normalized || undefined };
    }));

    // Filter out invalid refs
    const validRefs = processedRefs.filter(r => r.landmarks !== undefined) as Required<ReferenceImage>[];
    if (validRefs.length === 0) {
      alert("No valid poses detected in reference images! Please check your SOP images.");
      setState(prev => ({ ...prev, isProcessing: false, step: 'setup' }));
      return;
    }

    // 2. Process Dataset
    const dataset = [...state.dataset];
    let completed = 0;

    // Process in batches to not block UI
    const BATCH_SIZE = 5;
    for (let i = 0; i < dataset.length; i += BATCH_SIZE) {
      const batch = dataset.slice(i, i + BATCH_SIZE);
      
      await Promise.all(batch.map(async (img) => {
        const rawLandmarks = await detectPose(img.previewUrl);

        // ERROR CHECK 1: No Person Detected
        if (!rawLandmarks) {
          img.status = 'no_person';
          return;
        }

        // Check confidence (approximate using visibility avg)
        const avgVis = rawLandmarks.reduce((acc, l) => acc + (l.visibility || 0), 0) / rawLandmarks.length;
        if (avgVis < state.config.confidenceThreshold) {
          img.status = 'no_person';
          return;
        }

        const normalizedInput = normalizeLandmarks(rawLandmarks);
        if (!normalizedInput) {
          img.status = 'no_person';
          return;
        }

        // Geometric Similarity Calculation
        let minDistance = Infinity;
        let bestMatchId = '';

        for (const ref of validRefs) {
          const dist = calculatePoseDistance(normalizedInput, ref.landmarks);
          if (dist < minDistance) {
            minDistance = dist;
            bestMatchId = ref.id;
          }
        }

        img.distance = minDistance;

        // ERROR CHECK 2: Thresholding
        if (minDistance > state.config.maxDistanceThreshold) {
          img.status = 'uncertain';
        } else {
          img.status = 'classified';
          img.assignedCategory = bestMatchId;
        }
      }));

      completed += batch.length;
      setState(prev => ({ 
        ...prev, 
        progress: (completed / dataset.length) * 100 
      }));
      
      // Allow UI update
      await new Promise(r => setTimeout(r, 0));
    }

    setState(prev => ({ 
      ...prev, 
      dataset: dataset,
      isProcessing: false, 
      step: 'results',
      references: processedRefs // Store refs with landmarks for future use
    }));
  };

  const analyzeWithGemini = async (image: ImageFile) => {
     if (!process.env.API_KEY) {
       alert("API Key not found in environment. Cannot use Gemini.");
       return;
     }

     setAnalyzingId(image.id);

     try {
       const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
       
       // Convert blob url to base64
       const response = await fetch(image.previewUrl);
       const blob = await response.blob();
       const reader = new FileReader();
       
       const base64Promise = new Promise<string>((resolve) => {
         reader.onloadend = () => {
           const base64data = reader.result as string;
           resolve(base64data.split(',')[1]);
         };
         reader.readAsDataURL(blob);
       });

       const base64Data = await base64Promise;

       const modelResponse = await ai.models.generateContent({
         model: 'gemini-2.5-flash',
         contents: {
           parts: [
             { inlineData: { mimeType: blob.type, data: base64Data } },
             { text: "Analyze this factory worker image. Is there a person? What action are they performing? Is the image blurry or empty? Keep it brief (1 sentence)." }
           ]
         }
       });

       const text = modelResponse.text;

       setState(prev => ({
         ...prev,
         dataset: prev.dataset.map(img => 
           img.id === image.id ? { ...img, geminiAnalysis: text } : img
         )
       }));

     } catch (error) {
       console.error("Gemini Error:", error);
       alert("Failed to analyze with Gemini.");
     } finally {
       setAnalyzingId(null);
     }
  };

  const analyzeAllUncertainWithGemini = async () => {
    const uncertainImages = state.dataset.filter(img => img.status === 'uncertain' && !img.geminiAnalysis);
    if (uncertainImages.length === 0) {
      alert("No new uncertain images to analyze.");
      return;
    }

    if (!process.env.API_KEY) {
       alert("API Key not found in environment. Cannot use Gemini.");
       return;
    }

    if (!confirm(`This will analyze ${uncertainImages.length} images with Gemini. This may use a significant amount of your API quota. Continue?`)) {
      return;
    }
    
    for (const image of uncertainImages) {
        await analyzeWithGemini(image);
    }
    
    alert("Analysis of all uncertain images is complete.");
  };

  const downloadZip = async () => {
    if (isZipping) return;
    setIsZipping(true);
    console.log("Starting ZIP generation...");
    
    try {
      const zip = new JSZip();
      // Folders
      const uncertainFolder = zip.folder("_Uncertain_Needs_Review");
      const noPersonFolder = zip.folder("_No_Person_Detected");
      
      // Create folders for each reference
      const categoryFolders: Record<string, JSZip | null> = {};
      state.references.forEach(ref => {
        categoryFolders[ref.id] = zip.folder(ref.name);
      });

      // Add files
      for (const img of state.dataset) {
        let folder;
        if (img.status === 'no_person') {
          folder = noPersonFolder;
        } else if (img.status === 'uncertain') {
          folder = uncertainFolder;
        } else if (img.status === 'classified' && img.assignedCategory) {
          folder = categoryFolders[img.assignedCategory];
        }
        
        if(folder) {
          folder.file(img.file.name, img.file);
        }
      }

      console.log("Generating ZIP blob...");
      const content = await zip.generateAsync({ type: "blob" });
      console.log("Blob generated. Creating download link.");

      const url = URL.createObjectURL(content);
      const link = document.createElement("a");
      link.href = url;
      link.download = "classified_assembly_images.zip";
      
      // Append to body, click, and remove for reliable download
      document.body.appendChild(link);
      link.click();
      
      // Fix: Add delay before cleanup to prevent race condition
      setTimeout(() => {
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
        console.log("Download cleanup complete.");
      }, 2000);

    } catch (error) {
      console.error("Failed to generate or download ZIP file:", error);
      alert("An error occurred while creating the ZIP file. Please check the console for details.");
    } finally {
      setIsZipping(false);
    }
  };
    
  const downloadSelectiveZip = async (zipName: string, images: ImageFile[]) => {
    if (images.length === 0) {
      alert(`No images to download for "${zipName}".`);
      return;
    }
    if (isZipping) return;
    setIsZipping(true);
    
    console.log(`Starting ZIP generation for: ${zipName}`);
    
    try {
      const zip = new JSZip();
      // Add files to the root of the zip
      for (const img of images) {
        zip.file(img.file.name, img.file);
      }

      const content = await zip.generateAsync({ type: "blob" });
      const url = URL.createObjectURL(content);
      const link = document.createElement("a");
      link.href = url;
      
      // Sanitize filename
      const safeFilename = zipName.replace(/[^a-z0-9]/gi, '_').toLowerCase();
      link.download = `${safeFilename}.zip`;
      
      document.body.appendChild(link);
      link.click();
      
      // Fix: Add delay before cleanup
      setTimeout(() => {
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
      }, 2000);

    } catch (error) {
      console.error(`Failed to generate or download ZIP file for ${zipName}:`, error);
      alert(`An error occurred while creating the ZIP file for ${zipName}. Please check the console for details.`);
    } finally {
      setIsZipping(false);
    }
  };

  // --- Render Components ---

  const renderSetup = () => (
    <div className="space-y-6 animate-fade-in">
      <div className="bg-slate-800 p-6 rounded-lg border border-slate-700">
        <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
          <Settings className="text-blue-400" />
          1. Upload Standard Reference Images (SOP)
        </h2>
        <p className="text-slate-400 mb-4 text-sm">
          Upload one ideal image for each assembly step. These will be the "Target Poses".
        </p>
        
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
          {state.references.map(ref => (
            <div key={ref.id} className="relative group bg-slate-900 rounded p-2 border border-slate-700">
              <img src={ref.previewUrl} className="w-full h-32 object-cover rounded mb-2 opacity-80" />
              <input 
                type="text" 
                value={ref.name}
                onChange={(e) => handleUpdateRefName(ref.id, e.target.value)}
                className="w-full bg-slate-800 border border-slate-600 rounded px-2 py-1 text-xs text-center focus:border-blue-500 outline-none"
              />
               <button 
                onClick={() => handleRemoveRef(ref.id)}
                className="absolute top-1 right-1 bg-red-500/80 hover:bg-red-600 text-white p-1 rounded-full opacity-0 group-hover:opacity-100 transition-opacity"
              >
                <X size={12} />
              </button>
            </div>
          ))}
          <label className="border-2 border-dashed border-slate-600 hover:border-blue-500 hover:bg-slate-800/50 rounded-lg flex flex-col items-center justify-center h-44 cursor-pointer transition-colors">
            <ImagePlus className="text-slate-500 mb-2" />
            <span className="text-xs text-slate-500">Add Reference</span>
            <input type="file" multiple accept="image/*" onChange={handleReferenceUpload} className="hidden" />
          </label>
        </div>
      </div>

      <div className="flex justify-end">
        <button 
          onClick={() => setState(prev => ({ ...prev, step: 'upload' }))}
          disabled={state.references.length === 0}
          className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 disabled:cursor-not-allowed px-6 py-2 rounded-lg font-medium flex items-center gap-2"
        >
          Next: Upload Dataset <ChevronRight size={16} />
        </button>
      </div>
    </div>
  );

  const renderUpload = () => (
    <div className="space-y-6 animate-fade-in">
      <div className="bg-slate-800 p-6 rounded-lg border border-slate-700">
        <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
          <Upload className="text-blue-400" />
          2. Upload Unclassified Dataset
        </h2>
        <p className="text-slate-400 mb-6 text-sm">
          Select the folder containing your 2800 assembly line images.
        </p>

        <div className="border-2 border-dashed border-slate-600 rounded-xl p-10 flex flex-col items-center justify-center bg-slate-900/50">
           <input 
            type="file" 
            multiple 
            accept="image/*" 
            onChange={handleDatasetUpload} 
            className="hidden" 
            id="dataset-upload"
          />
          <label htmlFor="dataset-upload" className="cursor-pointer flex flex-col items-center">
            <FileImage size={48} className="text-slate-500 mb-4" />
            <span className="text-lg font-medium text-slate-300">
              {state.dataset.length > 0 ? `${state.dataset.length} images loaded` : "Click to select images"}
            </span>
            <span className="text-sm text-slate-500 mt-2">Supports JPG, PNG</span>
          </label>
        </div>
        
        {state.dataset.length > 0 && (
           <div className="mt-6 p-4 bg-slate-900 rounded border border-slate-700">
             <h3 className="text-sm font-semibold text-slate-300 mb-3">Classification Parameters</h3>
             
             <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
               <div>
                 <div className="flex justify-between text-xs mb-1">
                   <span className="text-slate-400">MediaPipe Confidence</span>
                   <span className="text-blue-400">{state.config.confidenceThreshold.toFixed(2)}</span>
                 </div>
                 <input 
                  type="range" min="0" max="1" step="0.05"
                  value={state.config.confidenceThreshold}
                  onChange={(e) => handleConfigChange('confidenceThreshold', parseFloat(e.target.value))}
                  className="w-full h-2 bg-slate-700 rounded-lg appearance-none cursor-pointer accent-blue-500"
                 />
                 <p className="text-[10px] text-slate-500 mt-1">Lower value = detects more people (potential false positives).</p>
               </div>
               
               <div>
                 <div className="flex justify-between text-xs mb-1">
                   <span className="text-slate-400">Max Distance Threshold (Strictness)</span>
                   <span className="text-blue-400">{state.config.maxDistanceThreshold.toFixed(2)}</span>
                 </div>
                 <input 
                  type="range" min="0.1" max="1.5" step="0.05"
                  value={state.config.maxDistanceThreshold}
                  onChange={(e) => handleConfigChange('maxDistanceThreshold', parseFloat(e.target.value))}
                  className="w-full h-2 bg-slate-700 rounded-lg appearance-none cursor-pointer accent-blue-500"
                 />
                 <p className="text-[10px] text-slate-500 mt-1">Lower value = stricter matching (more "Uncertain" results).</p>
               </div>
             </div>
           </div>
        )}
      </div>

      <div className="flex justify-between">
         <button 
          onClick={() => setState(prev => ({ ...prev, step: 'setup' }))}
          className="text-slate-400 hover:text-white px-4 py-2"
        >
          Back
        </button>
        <button 
          onClick={runClassification}
          disabled={state.dataset.length === 0}
          className="bg-green-600 hover:bg-green-500 disabled:opacity-50 disabled:cursor-not-allowed px-6 py-2 rounded-lg font-medium flex items-center gap-2 shadow-lg shadow-green-900/20"
        >
          <Play size={16} fill="currentColor" /> Start Classification
        </button>
      </div>
    </div>
  );

  const renderProcessing = () => (
    <div className="flex flex-col items-center justify-center h-64 animate-fade-in">
      <div className="w-full max-w-md bg-slate-800 rounded-full h-4 mb-4 overflow-hidden border border-slate-700">
        <div 
          className="bg-blue-500 h-full transition-all duration-300 ease-out"
          style={{ width: `${state.progress}%` }}
        />
      </div>
      <p className="text-slate-300 font-mono text-lg">{Math.round(state.progress)}%</p>
      <p className="text-slate-500 text-sm mt-2">Extracting skeletons & computing geometric distance...</p>
    </div>
  );

  const renderResults = () => {
    // Group results
    const grouped: Record<string, ImageFile[]> = {
      uncertain: [],
      no_person: []
    };
    state.references.forEach(r => grouped[r.id] = []);

    state.dataset.forEach(img => {
      if (img.status === 'no_person') grouped.no_person.push(img);
      else if (img.status === 'uncertain') grouped.uncertain.push(img);
      else if (img.assignedCategory) grouped[img.assignedCategory].push(img);
    });

    return (
      <div className="space-y-8 animate-fade-in pb-20">
        <div className="flex justify-between items-center bg-slate-800 p-4 rounded-lg border border-slate-700 sticky top-4 z-10 shadow-xl">
          <div>
            <h2 className="text-lg font-bold">Classification Complete</h2>
            <p className="text-xs text-slate-400">Processed {state.dataset.length} images</p>
          </div>
          <div className="flex gap-3">
             <button 
              onClick={() => setState(prev => ({ ...prev, step: 'upload' }))}
              className="px-4 py-2 text-sm text-slate-300 hover:text-white"
            >
              Restart
            </button>
            <button
              onClick={analyzeAllUncertainWithGemini}
              className="bg-purple-600 hover:bg-purple-500 px-4 py-2 rounded flex items-center gap-2 text-sm font-medium"
              title="Use Gemini to analyze all images in the 'Uncertain' category"
              disabled={state.dataset.filter(img => img.status === 'uncertain').length === 0}
            >
              <BrainCircuit size={16} /> Analyze All Uncertain
            </button>
            <button 
              onClick={downloadZip}
              disabled={isZipping}
              className="bg-blue-600 hover:bg-blue-500 disabled:bg-slate-600 disabled:cursor-not-allowed px-4 py-2 rounded flex items-center gap-2 text-sm font-medium shadow-lg transition-colors"
            >
              {isZipping ? <Loader size={16} className="animate-spin" /> : <Download size={16} />}
              {isZipping ? "Compressing..." : "Download All as ZIP"}
            </button>
          </div>
        </div>

        {/* Uncertainty Queue */}
        <section className="bg-slate-800/50 border border-yellow-700/30 rounded-lg p-6">
           <div className="flex justify-between items-center mb-4">
            <div className="flex items-center gap-2 text-yellow-500">
              <AlertTriangle />
              <h3 className="text-lg font-semibold">_Uncertain_Needs_Review ({grouped.uncertain.length})</h3>
            </div>
            <button
              onClick={() => downloadSelectiveZip('_Uncertain_Needs_Review', grouped.uncertain)}
              disabled={grouped.uncertain.length === 0 || isZipping}
              className="bg-yellow-700 hover:bg-yellow-600 disabled:bg-slate-600 disabled:cursor-not-allowed px-3 py-1 rounded flex items-center gap-2 text-xs font-medium text-yellow-100"
            >
              {isZipping ? <Loader size={14} className="animate-spin" /> : <Download size={14} />} Download
            </button>
          </div>
          <p className="text-sm text-slate-400 mb-4">
            These images exceeded the Max Distance Threshold ({state.config.maxDistanceThreshold}). They might be transition frames or outliers.
          </p>
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
            {grouped.uncertain.slice(0, 10).map(img => (
              <div key={img.id} className="bg-slate-900 rounded border border-slate-700 p-2 group relative">
                <img src={img.previewUrl} className="w-full h-32 object-cover rounded opacity-70 group-hover:opacity-100 transition-opacity" />
                <div className="mt-2 flex justify-between items-center">
                  <span className="text-[10px] text-slate-500 font-mono">Dist: {img.distance?.toFixed(3)}</span>
                  <button 
                    onClick={() => analyzeWithGemini(img)}
                    disabled={analyzingId === img.id}
                    className="text-[10px] bg-purple-900/50 hover:bg-purple-800 text-purple-200 px-2 py-1 rounded flex items-center gap-1 border border-purple-700/50"
                  >
                   {analyzingId === img.id ? '...' : <><BrainCircuit size={10}/> AI Analyze</>}
                  </button>
                </div>
                {img.geminiAnalysis && (
                  <div className="absolute bottom-0 left-0 right-0 bg-slate-900/95 text-[10px] p-2 border-t border-purple-500/30 text-purple-200">
                    {img.geminiAnalysis}
                  </div>
                )}
              </div>
            ))}
            {grouped.uncertain.length > 10 && (
              <div className="flex items-center justify-center text-slate-500 text-xs bg-slate-900/30 rounded">
                +{grouped.uncertain.length - 10} more
              </div>
            )}
            {grouped.uncertain.length === 0 && <span className="text-slate-500 text-sm italic">No uncertain images.</span>}
          </div>
        </section>

        {/* Categories */}
        <div className="grid grid-cols-1 gap-6">
          {state.references.map(ref => {
              const categoryImages = grouped[ref.id] || [];
              return (
                <section key={ref.id} className="bg-slate-800 rounded-lg p-6 border border-slate-700">
                   <div className="flex justify-between items-center mb-4">
                    <div className="flex items-center gap-2 text-green-400">
                      <CheckCircle size={20} />
                      <h3 className="text-lg font-semibold">{ref.name} ({categoryImages.length})</h3>
                    </div>
                    <button
                      onClick={() => downloadSelectiveZip(ref.name, categoryImages)}
                      disabled={categoryImages.length === 0 || isZipping}
                      className="bg-blue-700 hover:bg-blue-600 disabled:bg-slate-600 disabled:cursor-not-allowed px-3 py-1 rounded flex items-center gap-2 text-xs font-medium"
                    >
                      {isZipping ? <Loader size={14} className="animate-spin" /> : <Download size={14} />} Download
                    </button>
                  </div>
                  <div className="grid grid-cols-3 md:grid-cols-6 lg:grid-cols-8 gap-2">
                    {categoryImages.slice(0, 8).map(img => (
                       <div key={img.id} className="relative group">
                         <img src={img.previewUrl} className="w-full h-24 object-cover rounded border border-slate-600" />
                         <div className="absolute inset-0 bg-black/50 opacity-0 group-hover:opacity-100 flex items-center justify-center text-[10px] text-white rounded transition-opacity pointer-events-none">
                           D: {img.distance?.toFixed(3)}
                         </div>
                       </div>
                    ))}
                     {categoryImages.length > 8 && (
                      <div className="flex items-center justify-center text-slate-500 text-xs bg-slate-900 rounded h-24">
                        +{categoryImages.length - 8}
                      </div>
                    )}
                     {categoryImages.length === 0 && <span className="text-slate-500 text-sm italic col-span-full">No images classified in this category.</span>}
                  </div>
                </section>
              )
          })}
        </div>

        {/* No Person */}
        <section className="bg-slate-800/30 border border-slate-700 rounded-lg p-6 opacity-60">
           <div className="flex justify-between items-center mb-4">
            <div className="flex items-center gap-2 text-slate-400">
              <UserX size={20} />
              <h3 className="text-lg font-semibold">_No_Person_Detected ({grouped.no_person.length})</h3>
            </div>
            <button
              onClick={() => downloadSelectiveZip('_No_Person_Detected', grouped.no_person)}
              disabled={grouped.no_person.length === 0 || isZipping}
              className="bg-slate-600 hover:bg-slate-500 disabled:bg-slate-700 disabled:cursor-not-allowed px-3 py-1 rounded flex items-center gap-2 text-xs font-medium text-slate-200"
            >
              {isZipping ? <Loader size={14} className="animate-spin" /> : <Download size={14} />} Download
            </button>
          </div>
           <div className="grid grid-cols-4 md:grid-cols-8 gap-2">
            {grouped.no_person.slice(0, 8).map(img => (
               <img key={img.id} src={img.previewUrl} className="w-full h-20 object-cover rounded grayscale" />
            ))}
             {grouped.no_person.length > 8 && (
              <div className="flex items-center justify-center text-slate-500 text-xs bg-slate-900/30 rounded h-20">
                +{grouped.no_person.length - 8}
              </div>
            )}
             {grouped.no_person.length === 0 && <span className="text-slate-500 text-sm italic col-span-full">No images were moved here.</span>}
          </div>
        </section>
      </div>
    );
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-200 font-sans selection:bg-blue-500/30">
      <header className="bg-slate-900 border-b border-slate-800 py-4 px-6 flex justify-between items-center">
        <div className="flex items-center gap-3">
          <div className="bg-blue-600 p-2 rounded-lg">
            <BrainCircuit size={24} className="text-white" />
          </div>
          <div>
            <h1 className="text-xl font-bold tracking-tight text-white">AssemblyPose Pro</h1>
            <p className="text-xs text-slate-500">Geometric Computer Vision Classifier</p>
          </div>
        </div>
        <div className="text-xs text-slate-600 bg-slate-900 border border-slate-800 px-3 py-1 rounded-full hidden md:block">
          MediaPipe Vision + Gemini 2.5 Flash
        </div>
      </header>

      <main className="max-w-6xl mx-auto p-6">
        {state.step === 'setup' && renderSetup()}
        {state.step === 'upload' && renderUpload()}
        {state.step === 'processing' && renderProcessing()}
        {state.step === 'results' && renderResults()}
      </main>
    </div>
  );
};

export default App;