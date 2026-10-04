"use client";

import * as React from "react";
import { ChevronLeft, ChevronRight, ChevronsLeft, ChevronsRight } from "lucide-react";
import { Button } from "@/components/ui/button";

export interface PaginationControlsProps {
  currentPage: number;
  totalPages: number;
  onPageChange: (page: number) => void;
  totalItems?: number;
  pageSize?: number;
  isLoading?: boolean;
  className?: string;
  showItemCount?: boolean;
}

export function PaginationControls({
  currentPage,
  totalPages,
  onPageChange,
  totalItems,
  pageSize,
  isLoading = false,
  className = "",
  showItemCount = true,
}: PaginationControlsProps) {
  if (totalPages <= 1 && (!totalItems || totalItems === 0)) {
    return null;
  }

  const startItem = pageSize ? (currentPage - 1) * pageSize + 1 : undefined;
  const endItem = pageSize && totalItems ? Math.min(currentPage * pageSize, totalItems) : undefined;

  return (
    <div
      className={`flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4 font-mono text-xs ${className}`}
    >
      {/* Items count summary */}
      <div className="text-muted-foreground">
        {showItemCount && totalItems !== undefined && (
          <span>
            {startItem && endItem ? (
              <>
                Showing <strong className="text-foreground">{startItem}</strong>-
                <strong className="text-foreground">{endItem}</strong> of{" "}
                <strong className="text-foreground">{totalItems}</strong> records
              </>
            ) : (
              <>
                Total: <strong className="text-foreground">{totalItems}</strong> records
              </>
            )}
          </span>
        )}
      </div>

      {/* Page Navigation Buttons */}
      <div className="flex items-center gap-1.5 ml-auto">
        <Button
          variant="outline"
          size="sm"
          onClick={() => onPageChange(1)}
          disabled={currentPage <= 1 || isLoading}
          className="h-8 w-8 p-0"
          title="First Page"
        >
          <ChevronsLeft className="h-3.5 w-3.5" />
        </Button>

        <Button
          variant="outline"
          size="sm"
          onClick={() => onPageChange(currentPage - 1)}
          disabled={currentPage <= 1 || isLoading}
          className="h-8 px-2.5 gap-1"
          title="Previous Page"
        >
          <ChevronLeft className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">Prev</span>
        </Button>

        <span className="px-2 text-muted-foreground">
          Page <strong className="text-foreground">{currentPage}</strong> of{" "}
          <strong className="text-foreground">{Math.max(1, totalPages)}</strong>
        </span>

        <Button
          variant="outline"
          size="sm"
          onClick={() => onPageChange(currentPage + 1)}
          disabled={currentPage >= totalPages || isLoading}
          className="h-8 px-2.5 gap-1"
          title="Next Page"
        >
          <span className="hidden sm:inline">Next</span>
          <ChevronRight className="h-3.5 w-3.5" />
        </Button>

        <Button
          variant="outline"
          size="sm"
          onClick={() => onPageChange(totalPages)}
          disabled={currentPage >= totalPages || isLoading}
          className="h-8 w-8 p-0"
          title="Last Page"
        >
          <ChevronsRight className="h-3.5 w-3.5" />
        </Button>
      </div>
    </div>
  );
}
