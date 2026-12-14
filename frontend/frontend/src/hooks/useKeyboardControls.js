import { useEffect, useState } from "react";

const KEYS = ["w", "a", "s", "d"];

export function useKeyboardControls(enabled = true) {
  const [pressed, setPressed] = useState([]);

  useEffect(() => {
    if (!enabled) return;
    const isTyping = (target) => {
      const tag = target?.tagName?.toLowerCase();
      return ["input", "textarea", "select"].includes(tag) || target?.isContentEditable;
    };
    const down = (event) => {
      const key = event.key.toLowerCase();
      if (!KEYS.includes(key) || isTyping(event.target)) return;
      event.preventDefault();
      setPressed(current => current.includes(key) ? current : [...current, key]);
    };
    const up = (event) => {
      const key = event.key.toLowerCase();
      if (KEYS.includes(key)) setPressed(current => current.filter(item => item !== key));
    };
    const clear = () => setPressed([]);
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", clear);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", clear);
    };
  }, [enabled]);

  return pressed;
}