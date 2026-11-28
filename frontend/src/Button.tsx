import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva } from "class-variance-authority";
const variants = cva(
  "btn inline-flex items-center justify-center whitespace-nowrap font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300 disabled:pointer-events-none disabled:opacity-50",
  {
    variants: {
      variant: {
        default: "btn-default",
        primary: "btn-primary",
        ghost: "btn-ghost",
      },
    },
    defaultVariants: { variant: "default" },
  },
);
export const Button = React.forwardRef<
  HTMLButtonElement,
  React.ButtonHTMLAttributes<HTMLButtonElement> & {
    asChild?: boolean;
    variant?: "default" | "primary" | "ghost";
  }
>(({ asChild, variant, className = "", ...props }, ref) => {
  const Comp = asChild ? Slot : "button";
  return (
    <Comp ref={ref} className={variants({ variant, className })} {...props} />
  );
});
Button.displayName = "Button";
