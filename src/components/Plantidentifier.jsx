import { useState, useRef, useEffect } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { UploadCloud } from "lucide-react";

// Point this at your FastAPI server
const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

const ORGANS = [
  { value: "leaf", label: "Leaf" },
  { value: "flower", label: "Flower" },
  { value: "fruit", label: "Fruit" },
  { value: "bark", label: "Bark / Trunk" },
];

// Rotating loading messages, shown one at a time while a prediction is running.
const LOADING_MESSAGES = [
  "Looking closely at the leaves…",
  "Comparing against thousands of species…",
  "Checking veins and edges…",
  "Weighing the color and shape…",
  "Cross-referencing the botanical database…",
  "Narrowing down the candidates…",
  "Almost there…",
  "Double-checking the top match…",
  "Ranking the possibilities…",
  "Putting together your answer…",
];

function useLoadingMessage(active) {
  const [index, setIndex] = useState(0);

  useEffect(() => {
    if (!active) {
      setIndex(0);
      return;
    }
    const interval = setInterval(() => {
      setIndex((i) => (i + 1) % LOADING_MESSAGES.length);
    }, 1400);
    return () => clearInterval(interval);
  }, [active]);

  return LOADING_MESSAGES[index];
}

function ConfidenceBar({ value }) {
  const pct = Math.round(value * 100);
  return (
    <div className="w-full h-2 rounded-full bg-white border border-stone-200 overflow-hidden">
      <div
        className="h-full rounded-full bg-emerald-600 transition-all duration-700 ease-out"
        style={{ width: `${pct}%` }}
      />
    </div>
  );
}

function UploadSlot({ label, organ, onOrganChange, image, onImageChange, disabled }) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFile = (file) => {
    if (!file || !file.type?.startsWith("image/")) return;
    onImageChange({ file, preview: URL.createObjectURL(file) });
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between">
        <span className="text-sm font-medium text-stone-700">{label}</span>
        <Select value={organ} onValueChange={onOrganChange} disabled={disabled}>
          <SelectTrigger className="h-8 w-[132px] text-sm">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {ORGANS.map((o) => (
              <SelectItem key={o.value} value={o.value}>
                {o.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>

      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        disabled={disabled}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          if (disabled) return;
          const file = e.dataTransfer.files?.[0];
          handleFile(file);
        }}
        className={`relative aspect-square w-full rounded-xl border-2 border-dashed transition-colors overflow-hidden bg-stone-50 flex flex-col items-center justify-center gap-2
          ${isDragging ? "border-emerald-600 bg-emerald-50" : "border-stone-300 hover:border-emerald-500"}`}
      >
        {image ? (
          <img src={image.preview} alt={label} className="w-full h-full object-cover" />
        ) : (
          <>
            <UploadCloud
              className={`h-6 w-6 ${isDragging ? "text-emerald-600" : "text-stone-400"}`}
              strokeWidth={1.5}
            />
            <span className="text-stone-400 text-sm px-4 text-center">
              {isDragging ? "Drop it here" : `Drag & drop or tap to upload ${label.toLowerCase()}`}
            </span>
          </>
        )}

        {isDragging && (
          <div className="absolute inset-0 border-2 border-emerald-600 rounded-xl pointer-events-none" />
        )}
      </button>

      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          handleFile(file);
        }}
      />
    </div>
  );
}

export default function PlantIdentifier() {
  const [primaryImage, setPrimaryImage] = useState(null);
  const [primaryOrgan, setPrimaryOrgan] = useState("leaf");
  const [secondImage, setSecondImage] = useState(null);
  const [secondOrgan, setSecondOrgan] = useState("flower");

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null); // API response
  const [needsSecond, setNeedsSecond] = useState(false);
  const [error, setError] = useState(null);

  const loadingMessage = useLoadingMessage(loading);

  const reset = () => {
    setPrimaryImage(null);
    setSecondImage(null);
    setResult(null);
    setNeedsSecond(false);
    setError(null);
  };

  const identifyPrimary = async () => {
    if (!primaryImage) return;
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("image", primaryImage.file);
      form.append("organ", primaryOrgan);

      const res = await fetch(`${API_BASE}/predict`, { method: "POST", body: form });
      if (!res.ok) throw new Error(`Server error ${res.status}`);
      const data = await res.json();

      setResult(data);
      setNeedsSecond(!data.confident);
    } catch (err) {
      setError(err.message || "Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  const identifyFusion = async () => {
    if (!primaryImage || !secondImage) return;
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("image_a", primaryImage.file);
      form.append("organ_a", primaryOrgan);
      form.append("image_b", secondImage.file);
      form.append("organ_b", secondOrgan);

      const res = await fetch(`${API_BASE}/predict-fusion`, { method: "POST", body: form });
      if (!res.ok) throw new Error(`Server error ${res.status}`);
      const data = await res.json();

      setResult(data);
      setNeedsSecond(false);
    } catch (err) {
      setError(err.message || "Fusion prediction failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card className="max-w-lg mx-auto border-stone-200 bg-white">
      <CardHeader>
        <CardTitle className="text-emerald-800">Plant Species Identifier</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-6">
        <div className={`grid ${needsSecond || secondImage ? "grid-cols-2" : "grid-cols-1"} gap-4`}>
          <UploadSlot
            label="Photo 1"
            organ={primaryOrgan}
            onOrganChange={setPrimaryOrgan}
            image={primaryImage}
            onImageChange={setPrimaryImage}
            disabled={loading}
          />

          {(needsSecond || secondImage) && (
            <UploadSlot
              label="Photo 2"
              organ={secondOrgan}
              onOrganChange={setSecondOrgan}
              image={secondImage}
              onImageChange={setSecondImage}
              disabled={loading}
            />
          )}
        </div>

        {needsSecond && !result?.confident && (
          <p className="text-sm text-amber-700 bg-amber-50 border border-amber-200 rounded-md px-3 py-2">
            Not sure from the {primaryOrgan} alone — add a {secondOrgan === primaryOrgan ? "different organ, e.g. flower or fruit" : secondOrgan} photo for a more confident answer.
          </p>
        )}

        {error && (
          <p className="text-sm text-rose-700 bg-rose-50 border border-rose-200 rounded-md px-3 py-2">
            {error}
          </p>
        )}

        {loading && (
          <p className="text-sm text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-md px-3 py-2 text-center transition-opacity">
            {loadingMessage}
          </p>
        )}

        <div className="flex gap-2">
          {!needsSecond || !secondImage ? (
            <Button
              onClick={identifyPrimary}
              disabled={!primaryImage || loading}
              className="flex-1 bg-emerald-700 hover:bg-emerald-800"
            >
              {loading ? "Identifying…" : "Identify"}
            </Button>
          ) : (
            <Button
              onClick={identifyFusion}
              disabled={!secondImage || loading}
              className="flex-1 bg-emerald-700 hover:bg-emerald-800"
            >
              {loading ? "Combining photos…" : "Get final answer"}
            </Button>
          )}
          {(primaryImage || result) && (
            <Button variant="outline" onClick={reset} disabled={loading}>
              Reset
            </Button>
          )}
        </div>

        {result && (
          <div className="border-t border-stone-200 pt-4 flex flex-col gap-3">
            <div className="flex items-baseline justify-between">
              <span className="text-lg font-semibold text-stone-900">
                {result.top_species_name}
              </span>
              <span className="text-sm text-stone-500">
                {Math.round(result.confidence * 100)}% confident
              </span>
            </div>
            <ConfidenceBar value={result.confidence} />

            {result.individual && (
              <p className="text-xs text-stone-500">
                Fused from {Object.entries(result.individual)
                  .map(([organ, c]) => `${organ} ${Math.round(c * 100)}%`)
                  .join(" + ")}
              </p>
            )}

            <div className="flex flex-col gap-1 mt-2">
              <span className="text-xs uppercase tracking-wide text-stone-400">Other candidates</span>
              {result.top_k?.slice(1).map((c) => (
                <div key={c.species_id} className="flex justify-between text-sm text-stone-600">
                  <span>{c.species_name}</span>
                  <span>{Math.round(c.confidence * 100)}%</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}