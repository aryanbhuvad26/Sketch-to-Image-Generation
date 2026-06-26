import React, { useState, useRef } from "react";
import {
  Upload,
  Sparkles,
  Loader2,
  AlertCircle,
  Moon,
  Sun,
  Search,
  AlertTriangle,
  FileText,
  Calendar,
  MapPin,
  User,
} from "lucide-react";

export default function Sketch2PhotoUI() {
  const [sketchImage, setSketchImage] = useState(null);
  const [sketchPreview, setSketchPreview] = useState(null);
  const [generatedImage, setGeneratedImage] = useState(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [isSearching, setIsSearching] = useState(false);
  const [error, setError] = useState(null);
  const [criminalRecords, setCriminalRecords] = useState(null);
  const [darkMode, setDarkMode] = useState(false);
  const fileInputRef = useRef(null);

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSketchImage(file);
      setGeneratedImage(null);
      setCriminalRecords(null);
      setError(null);

      const reader = new FileReader();
      reader.onload = (e) => {
        setSketchPreview(e.target.result);
      };
      reader.readAsDataURL(file);
    }
  };

  const handleGenerate = async () => {
    if (!sketchImage) {
      setError("Please upload a sketch first");
      return;
    }

    setIsGenerating(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append("sketch", sketchImage);

      const response = await fetch("http://localhost:5000/api/generate", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error("Generation failed");
      }

      const data = await response.json();

      if (data.success) {
        setGeneratedImage(data.image);
      } else {
        setError(data.error || "Failed to generate image");
      }
    } catch (err) {
      setError(
        "Failed to connect to server. Make sure Flask backend is running."
      );
      console.error(err);
    } finally {
      setIsGenerating(false);
    }
  };

  const handleSearchDatabase = async () => {
    if (!generatedImage) {
      setError("Please generate a photo first");
      return;
    }

    if (!sketchImage) {
      setError("Original sketch not found");
      return;
    }

    setIsSearching(true);
    setError(null);

    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 90000); // 90 second timeout for multi-model search

      // Send the ORIGINAL SKETCH (not generated photo) for database search
      const formData = new FormData();
      formData.append("sketch", sketchImage);

      const response = await fetch(
        "http://localhost:5000/api/check-criminal-records",
        {
          method: "POST",
          body: formData,
          signal: controller.signal,
        }
      );

      clearTimeout(timeoutId);

      if (!response.ok) {
        throw new Error("Search failed");
      }

      const data = await response.json();
      console.log(data);

      if (data.found) {
        setCriminalRecords({
          found: true,
          records: data.record ? [data.record] : [],
        });
      } else {
        setCriminalRecords({
          found: false,
          message: data.message || "No criminal records found",
        });
      }
    } catch (err) {
      if (err.name === "AbortError") {
        setError(
          "Search timeout - multi-model search takes time. Try again or reduce database size."
        );
      } else {
        setError(
          "Failed to search database. Check if Flask backend is running."
        );
      }
      console.error(err);
    } finally {
      setIsSearching(false);
    }
  };

  const handleGenerateAnother = () => {
    setSketchImage(null);
    setSketchPreview(null);
    setGeneratedImage(null);
    setCriminalRecords(null);
    setError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  return (
    <div
      className={`min-h-screen transition-colors duration-300 ${
        darkMode
          ? "bg-gradient-to-br from-gray-900 via-purple-900 to-gray-900"
          : "bg-gradient-to-br from-purple-50 via-blue-50 to-pink-50"
      }`}
    >
      <header
        className={`shadow-sm border-b ${
          darkMode ? "bg-gray-800 border-gray-700" : "bg-white border-gray-200"
        }`}
      >
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-gradient-to-br from-purple-500 to-pink-500 rounded-lg">
                <Sparkles className="w-8 h-8 text-white" />
              </div>
              <div>
                <h1 className="text-3xl font-bold bg-gradient-to-r from-purple-600 to-pink-600 bg-clip-text text-transparent">
                  Sketch 2 Face
                </h1>
                <p
                  className={`text-sm mt-1 ${
                    darkMode ? "text-gray-400" : "text-gray-600"
                  }`}
                >
                  Transform sketches into photos and check criminal records
                </p>
              </div>
            </div>

            <button
              onClick={() => setDarkMode(!darkMode)}
              className={`p-3 rounded-lg transition-all duration-300 ${
                darkMode
                  ? "bg-gray-700 hover:bg-gray-600 text-yellow-400"
                  : "bg-gray-100 hover:bg-gray-200 text-gray-700"
              }`}
              aria-label="Toggle dark mode"
            >
              {darkMode ? (
                <Sun className="w-6 h-6" />
              ) : (
                <Moon className="w-6 h-6" />
              )}
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {/* Upload or Side by Side Display */}
        {!sketchPreview ? (
          // Initial Upload State
          <div
            className={`rounded-2xl shadow-lg p-8 mb-6 ${
              darkMode ? "bg-gray-800" : "bg-white"
            }`}
          >
            <h2
              className={`text-2xl font-semibold mb-6 flex items-center gap-2 ${
                darkMode ? "text-white" : "text-gray-800"
              }`}
            >
              <Upload className="w-6 h-6 text-purple-600" />
              Upload Sketch
            </h2>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleFileSelect}
              className="hidden"
              id="sketch-upload"
            />

            <label htmlFor="sketch-upload" className="cursor-pointer block">
              <div
                className={`border-4 border-dashed rounded-xl p-16 text-center transition-all duration-300 ${
                  darkMode
                    ? "border-purple-500 hover:border-purple-400 hover:bg-gray-700"
                    : "border-purple-300 hover:border-purple-500 hover:bg-purple-50"
                }`}
              >
                <Upload
                  className={`w-20 h-20 mx-auto mb-4 ${
                    darkMode ? "text-purple-400" : "text-purple-400"
                  }`}
                />
                <p
                  className={`text-xl font-medium mb-2 ${
                    darkMode ? "text-gray-200" : "text-gray-700"
                  }`}
                >
                  Click to upload sketch
                </p>
                <p
                  className={`text-sm ${
                    darkMode ? "text-gray-400" : "text-gray-500"
                  }`}
                >
                  PNG, JPG, JPEG up to 10MB
                </p>
              </div>
            </label>
          </div>
        ) : (
          // Side by Side View
          <div
            className={`rounded-2xl shadow-lg p-8 mb-6 ${
              darkMode ? "bg-gray-800" : "bg-white"
            }`}
          >
            <h2
              className={`text-2xl font-semibold mb-6 ${
                darkMode ? "text-white" : "text-gray-800"
              }`}
            >
              Results
            </h2>

            <div className="grid md:grid-cols-2 gap-8">
              {/* Sketch Section */}
              <div className="space-y-4">
                <h3
                  className={`text-lg font-medium flex items-center gap-2 ${
                    darkMode ? "text-gray-300" : "text-gray-700"
                  }`}
                >
                  <Upload
                    className={`w-5 h-5 ${
                      darkMode ? "text-gray-400" : "text-gray-500"
                    }`}
                  />
                  Original Sketch
                </h3>
                <div
                  className={`relative aspect-square rounded-xl overflow-hidden shadow-md ${
                    darkMode ? "bg-gray-700" : "bg-gray-100"
                  }`}
                >
                  <img
                    src={sketchPreview}
                    alt="Uploaded sketch"
                    className="w-full h-full object-contain"
                  />
                </div>
              </div>

              {/* Photo Section */}
              <div className="space-y-4">
                <h3
                  className={`text-lg font-medium flex items-center gap-2 ${
                    darkMode ? "text-gray-300" : "text-gray-700"
                  }`}
                >
                  <Sparkles className="w-5 h-5 text-purple-600" />
                  Generated Photo
                </h3>
                <div
                  className={`relative aspect-square rounded-xl overflow-hidden shadow-md ${
                    darkMode
                      ? "bg-gradient-to-br from-gray-700 to-purple-900"
                      : "bg-gradient-to-br from-purple-100 to-pink-100"
                  }`}
                >
                  {isGenerating ? (
                    <div className="absolute inset-0 flex items-center justify-center">
                      <div className="text-center">
                        <Loader2 className="w-12 h-12 text-purple-600 animate-spin mx-auto mb-4" />
                        <p
                          className={`font-medium ${
                            darkMode ? "text-gray-300" : "text-gray-600"
                          }`}
                        >
                          Generating photo...
                        </p>
                      </div>
                    </div>
                  ) : error ? (
                    <div className="absolute inset-0 flex items-center justify-center p-6">
                      <div className="text-center">
                        <AlertCircle className="w-12 h-12 text-red-500 mx-auto mb-4" />
                        <p
                          className={`font-medium text-red-600 ${
                            darkMode ? "text-red-400" : "text-red-600"
                          }`}
                        >
                          {error}
                        </p>
                      </div>
                    </div>
                  ) : generatedImage ? (
                    <img
                      src={generatedImage}
                      alt="Generated photo"
                      className="w-full h-full object-contain"
                    />
                  ) : (
                    <div className="absolute inset-0 flex items-center justify-center">
                      <p
                        className={`text-center px-4 ${
                          darkMode ? "text-gray-500" : "text-gray-400"
                        }`}
                      >
                        Click "Generate Photo" to create image
                      </p>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Action Buttons */}
        {sketchPreview && (
          <div className="flex flex-col gap-4 mb-6">
            {!generatedImage && !error && (
              <button
                onClick={handleGenerate}
                disabled={isGenerating}
                className="w-full px-8 py-4 bg-gradient-to-r from-purple-600 to-pink-600 text-white rounded-xl font-semibold text-lg shadow-lg hover:shadow-xl transform hover:scale-105 transition-all duration-300 disabled:opacity-50 disabled:cursor-not-allowed disabled:transform-none flex items-center justify-center gap-3"
              >
                {isGenerating ? (
                  <>
                    <Loader2 className="w-6 h-6 animate-spin" />
                    Generating Photo...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-6 h-6" />
                    Generate Photo
                  </>
                )}
              </button>
            )}

            {generatedImage && !criminalRecords && (
              <button
                onClick={handleSearchDatabase}
                disabled={isSearching}
                className="w-full px-8 py-4 bg-gradient-to-r from-blue-600 to-cyan-600 text-white rounded-xl font-semibold text-lg shadow-lg hover:shadow-xl transform hover:scale-105 transition-all duration-300 disabled:opacity-50 disabled:cursor-not-allowed disabled:transform-none flex items-center justify-center gap-3"
              >
                {isSearching ? (
                  <>
                    <Loader2 className="w-6 h-6 animate-spin" />
                    Searching Database...
                  </>
                ) : (
                  <>
                    <Search className="w-6 h-6" />
                    Search Criminal Database
                  </>
                )}
              </button>
            )}

            <button
              onClick={handleGenerateAnother}
              className={`w-full px-6 py-3 rounded-xl font-semibold shadow-md hover:shadow-lg transition-all duration-300 ${
                darkMode
                  ? "bg-gray-700 hover:bg-gray-600 text-white"
                  : "bg-gray-200 hover:bg-gray-300 text-gray-800"
              }`}
            >
              Generate Another Photo
            </button>
          </div>
        )}

        {/* Criminal Records Display */}
        {criminalRecords && (
          <div
            className={`rounded-2xl shadow-lg p-8 ${
              darkMode ? "bg-gray-800" : "bg-white"
            }`}
          >
            {criminalRecords.found === false ? (
              <div className="text-center py-8">
                <div
                  className={`w-20 h-20 rounded-full mx-auto mb-4 flex items-center justify-center ${
                    darkMode ? "bg-green-900" : "bg-green-100"
                  }`}
                >
                  <Search className="w-10 h-10 text-green-600" />
                </div>
                <h3
                  className={`text-2xl font-semibold mb-2 ${
                    darkMode ? "text-white" : "text-gray-800"
                  }`}
                >
                  No Records Found
                </h3>
                <p
                  className={`${darkMode ? "text-gray-400" : "text-gray-600"}`}
                >
                  This person has no criminal records in our database
                </p>
              </div>
            ) : (
              <div>
                <div className="flex items-center gap-3 mb-6">
                  <div className="p-3 bg-red-100 rounded-lg">
                    <AlertTriangle className="w-8 h-8 text-red-600" />
                  </div>
                  <div>
                    <h3
                      className={`text-2xl font-bold ${
                        darkMode ? "text-white" : "text-gray-800"
                      }`}
                    >
                      Criminal Records Found
                    </h3>
                    <p
                      className={`text-sm ${
                        darkMode ? "text-gray-400" : "text-gray-600"
                      }`}
                    >
                      {criminalRecords.records?.length || 0} record(s) found
                    </p>
                    <span
                      className={`text-md ${
                        darkMode ? "text-gray-400" : "text-gray-600"
                      }`}
                    >
                      Similarity score:{" "}
                      <span
                        className={`font-semibold ${
                          darkMode ? "text-white" : "text-gray-800"
                        }`}
                      >
                        {criminalRecords.records?.[0]?.similarity || "N/A"}
                      </span>
                    </span>
                    &nbsp;&nbsp;&nbsp;&nbsp;
                    <span
                      className={`text-md ${
                        darkMode ? "text-gray-400" : "text-gray-600"
                      }`}
                    >
                      Confidence score:{" "}
                      <span
                        className={`font-semibold ${
                          darkMode ? "text-white" : "text-gray-800"
                        }`}
                      >
                        {criminalRecords.records?.[0]?.confidence || "N/A"}
                      </span>
                    </span>
                  </div>
                </div>

                <div className="space-y-4">
                  {criminalRecords.records?.map((record, index) => (
                    <div
                      key={index}
                      className={`border rounded-xl p-6 ${
                        darkMode
                          ? "bg-gray-700 border-gray-600"
                          : "bg-gray-50 border-gray-200"
                      }`}
                    >
                      <div className="grid md:grid-cols-2 gap-4">
                        {/* Criminal ID */}
                        <div className="flex items-start gap-3">
                          <User
                            className={`w-5 h-5 mt-1 ${
                              darkMode ? "text-gray-400" : "text-gray-600"
                            }`}
                          />
                          <div>
                            <p
                              className={`text-sm font-medium ${
                                darkMode ? "text-gray-400" : "text-gray-600"
                              }`}
                            >
                              Criminal ID
                            </p>
                            <p
                              className={`font-semibold ${
                                darkMode ? "text-white" : "text-gray-800"
                              }`}
                            >
                              {record.criminal_id}
                            </p>
                          </div>
                        </div>

                        {/* Name */}
                        <div className="flex items-start gap-3">
                          <User
                            className={`w-5 h-5 mt-1 ${
                              darkMode ? "text-gray-400" : "text-gray-600"
                            }`}
                          />
                          <div>
                            <p
                              className={`text-sm font-medium ${
                                darkMode ? "text-gray-400" : "text-gray-600"
                              }`}
                            >
                              Name
                            </p>
                            <p
                              className={`font-semibold ${
                                darkMode ? "text-white" : "text-gray-800"
                              }`}
                            >
                              {record.name}
                            </p>
                          </div>
                        </div>

                        {/* Age */}
                        <div className="flex items-start gap-3">
                          <User
                            className={`w-5 h-5 mt-1 ${
                              darkMode ? "text-gray-400" : "text-gray-600"
                            }`}
                          />
                          <div>
                            <p
                              className={`text-sm font-medium ${
                                darkMode ? "text-gray-400" : "text-gray-600"
                              }`}
                            >
                              Age
                            </p>
                            <p
                              className={`font-semibold ${
                                darkMode ? "text-white" : "text-gray-800"
                              }`}
                            >
                              {record.age}
                            </p>
                          </div>
                        </div>

                        {/* Crime Type */}
                        <div className="flex items-start gap-3">
                          <FileText
                            className={`w-5 h-5 mt-1 ${
                              darkMode ? "text-gray-400" : "text-gray-600"
                            }`}
                          />
                          <div>
                            <p
                              className={`text-sm font-medium ${
                                darkMode ? "text-gray-400" : "text-gray-600"
                              }`}
                            >
                              Crime Type
                            </p>
                            <p
                              className={`font-semibold ${
                                darkMode ? "text-white" : "text-gray-800"
                              }`}
                            >
                              {record.crime_type}
                            </p>
                          </div>
                        </div>

                        {/* IPC Sections */}
                        <div className="flex items-start gap-3">
                          <FileText
                            className={`w-5 h-5 mt-1 ${
                              darkMode ? "text-gray-400" : "text-gray-600"
                            }`}
                          />
                          <div>
                            <p
                              className={`text-sm font-medium ${
                                darkMode ? "text-gray-400" : "text-gray-600"
                              }`}
                            >
                              IPC Sections
                            </p>
                            <p
                              className={`font-semibold ${
                                darkMode ? "text-white" : "text-gray-800"
                              }`}
                            >
                              {record.ipc_sections}
                            </p>
                          </div>
                        </div>

                        {/* No of crimes */}
                        <div className="flex items-start gap-3">
                          <FileText
                            className={`w-5 h-5 mt-1 ${
                              darkMode ? "text-gray-400" : "text-gray-600"
                            }`}
                          />
                          <div>
                            <p
                              className={`text-sm font-medium ${
                                darkMode ? "text-gray-400" : "text-gray-600"
                              }`}
                            >
                              No. of Crimes
                            </p>
                            <p
                              className={`font-semibold ${
                                darkMode ? "text-white" : "text-gray-800"
                              }`}
                            >
                              {record.no_of_crimes}
                            </p>
                          </div>
                        </div>

                        {/* Location */}
                        <div className="flex items-start gap-3">
                          <MapPin
                            className={`w-5 h-5 mt-1 ${
                              darkMode ? "text-gray-400" : "text-gray-600"
                            }`}
                          />
                          <div>
                            <p
                              className={`text-sm font-medium ${
                                darkMode ? "text-gray-400" : "text-gray-600"
                              }`}
                            >
                              Location
                            </p>
                            <p
                              className={`font-semibold ${
                                darkMode ? "text-white" : "text-gray-800"
                              }`}
                            >
                              {record.location_of_crime}
                            </p>
                          </div>
                        </div>

                        {/* Date of last crime */}
                        <div className="flex items-start gap-3">
                          <Calendar
                            className={`w-5 h-5 mt-1 ${
                              darkMode ? "text-gray-400" : "text-gray-600"
                            }`}
                          />
                          <div>
                            <p
                              className={`text-sm font-medium ${
                                darkMode ? "text-gray-400" : "text-gray-600"
                              }`}
                            >
                              Date of Last Crime
                            </p>
                            <p
                              className={`font-semibold ${
                                darkMode ? "text-white" : "text-gray-800"
                              }`}
                            >
                              {record.date_of_last_crime}
                            </p>
                          </div>
                        </div>

                        {/* Arrest Status */}
                        <div className="flex items-start gap-3">
                          <FileText
                            className={`w-5 h-5 mt-1 ${
                              darkMode ? "text-gray-400" : "text-gray-600"
                            }`}
                          />
                          <div>
                            <p
                              className={`text-sm font-medium ${
                                darkMode ? "text-gray-400" : "text-gray-600"
                              }`}
                            >
                              Arrest Status
                            </p>
                            <p
                              className={`font-semibold ${
                                darkMode ? "text-white" : "text-gray-800"
                              }`}
                            >
                              {record.arrest_status}
                            </p>
                          </div>
                        </div>

                        {/* Punishment Duration */}
                        <div className="flex items-start gap-3">
                          <FileText
                            className={`w-5 h-5 mt-1 ${
                              darkMode ? "text-gray-400" : "text-gray-600"
                            }`}
                          />
                          <div>
                            <p
                              className={`text-sm font-medium ${
                                darkMode ? "text-gray-400" : "text-gray-600"
                              }`}
                            >
                              Punishment Duration
                            </p>
                            <p
                              className={`font-semibold ${
                                darkMode ? "text-white" : "text-gray-800"
                              }`}
                            >
                              {record.punishment_duration}
                            </p>
                          </div>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Info Cards */}
        <div className="grid md:grid-cols-3 gap-6 mt-8">
          <div
            className={`rounded-xl p-6 shadow-md ${
              darkMode ? "bg-gray-800" : "bg-white"
            }`}
          >
            <div
              className={`w-12 h-12 rounded-lg flex items-center justify-center mb-4 ${
                darkMode ? "bg-purple-900" : "bg-purple-100"
              }`}
            >
              <Upload className="w-6 h-6 text-purple-600" />
            </div>
            <h3
              className={`font-semibold mb-2 ${
                darkMode ? "text-white" : "text-gray-800"
              }`}
            >
              1. Upload
            </h3>
            <p
              className={`text-sm ${
                darkMode ? "text-gray-400" : "text-gray-600"
              }`}
            >
              Upload a hand-drawn sketch of the suspect
            </p>
          </div>

          <div
            className={`rounded-xl p-6 shadow-md ${
              darkMode ? "bg-gray-800" : "bg-white"
            }`}
          >
            <div
              className={`w-12 h-12 rounded-lg flex items-center justify-center mb-4 ${
                darkMode ? "bg-pink-900" : "bg-pink-100"
              }`}
            >
              <Sparkles className="w-6 h-6 text-pink-600" />
            </div>
            <h3
              className={`font-semibold mb-2 ${
                darkMode ? "text-white" : "text-gray-800"
              }`}
            >
              2. Generate
            </h3>
            <p
              className={`text-sm ${
                darkMode ? "text-gray-400" : "text-gray-600"
              }`}
            >
              AI creates a realistic photo from the sketch
            </p>
          </div>

          <div
            className={`rounded-xl p-6 shadow-md ${
              darkMode ? "bg-gray-800" : "bg-white"
            }`}
          >
            <div
              className={`w-12 h-12 rounded-lg flex items-center justify-center mb-4 ${
                darkMode ? "bg-blue-900" : "bg-blue-100"
              }`}
            >
              <Search className="w-6 h-6 text-blue-600" />
            </div>
            <h3
              className={`font-semibold mb-2 ${
                darkMode ? "text-white" : "text-gray-800"
              }`}
            >
              3. Search
            </h3>
            <p
              className={`text-sm ${
                darkMode ? "text-gray-400" : "text-gray-600"
              }`}
            >
              Search database for criminal records
            </p>
          </div>
        </div>
      </main>

      <footer
        className={`mt-16 py-8 border-t ${
          darkMode ? "bg-gray-800 border-gray-700" : "bg-white border-gray-200"
        }`}
      >
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 text-center">
          <p className={darkMode ? "text-gray-400" : "text-gray-600"}>
            Powered by Pix2Pix AI Model • Built with React & Flask
          </p>
        </div>
      </footer>
    </div>
  );
}
