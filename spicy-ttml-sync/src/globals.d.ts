// Minimal ambient declarations for Spicetify and React globals used by the
// extension. Spicetify injects `Spicetify`, `React` and `ReactDOM` into the
// window before any extension loads.

declare const Spicetify: any;
declare const ReactDOM: any;

declare namespace React {
  type CSSProperties = Record<string, string | number | undefined>;
  interface ChangeEvent<T = Element> {
    target: T;
    currentTarget: T;
  }
}

declare const React: {
  createElement(type: any, props?: any, ...children: any[]): any;
  useState<T>(initial: T | (() => T)): [
    T,
    (value: T | ((previous: T) => T)) => void,
  ];
};

declare namespace JSX {
  interface IntrinsicElements {
    [elementName: string]: any;
  }
}

declare module "*.css" {
  const content: string;
  export default content;
}

declare interface Window {
  Spicetify: any;
  React: any;
  ReactDOM: any;
}
