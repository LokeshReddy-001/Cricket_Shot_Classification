import React from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import Analyze from "./pages/Analyze";
import Results, { NotFound } from "./pages/Results";
import "./assets/beta.css";
import "./assets/app.css";

createRoot(document.getElementById("root")).render(
  <BrowserRouter>
    <Routes>
      <Route element={<Layout/>}>
        <Route element={<Analyze/>}>
          <Route index element={null}/>
          <Route path="analyze" element={null}/>
        </Route>
        <Route path="results/:jobId" element={<Results/>}/>
        <Route path="results/:jobId/shots/:shotId" element={<Results/>}/>
        <Route path="*" element={<NotFound/>}/>
      </Route>
    </Routes>
  </BrowserRouter>
);
