import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Plus, RefreshCw, Search, ArrowRight } from "lucide-react";
import { useResearchProjects, useCreateResearch } from "@/api/research";
import { WorkbenchStateNotice } from "@/components/runs/WorkbenchStateNotice";
import { describeQueryError } from "@/components/runs/format";
import { ResearchDetail } from "./ResearchDetail";
import { ResearchProjectGrid, type ResearchProjectSummary } from "./ResearchProjectGrid";

interface CreateResearchDraftDialogProps {
    isOpen: boolean;
    onOpenChange: (open: boolean) => void;
    newProject: { title: string; topic: string; description: string };
    onProjectChange: (next: { title: string; topic: string; description: string }) => void;
    onCreate: () => void;
    isPending: boolean;
    isError: boolean;
    error: unknown;
}

function CreateResearchDraftDialog({
    isOpen,
    onOpenChange,
    newProject,
    onProjectChange,
    onCreate,
    isPending,
    isError,
    error,
}: CreateResearchDraftDialogProps) {
    return (
        <Dialog open={isOpen} onOpenChange={onOpenChange}>
            <DialogTrigger asChild>
                <Button className="gap-2">
                    <Plus aria-hidden="true" className="h-4 w-4" /> New Research Draft
                </Button>
            </DialogTrigger>
            <DialogContent>
                <DialogHeader>
                    <DialogTitle>Create Research Project Draft</DialogTitle>
                    <DialogDescription>
                        Save a draft project record. Saving a draft does not start a live run or call any model provider.
                    </DialogDescription>
                </DialogHeader>
                <div className="space-y-4 py-4">
                    <div className="space-y-2">
                        <label className="text-sm font-medium" htmlFor="research-title">Title</label>
                        <Input
                            id="research-title"
                            placeholder="e.g. Q2 Competitor Analysis"
                            value={newProject.title}
                            onChange={(e) => {
                                onProjectChange({ ...newProject, title: e.target.value });
                            }}
                        />
                    </div>
                    <div className="space-y-2">
                        <label className="text-sm font-medium" htmlFor="research-topic">Topic / Objective</label>
                        <Input
                            id="research-topic"
                            placeholder="Draft objective to record for later review"
                            value={newProject.topic}
                            onChange={(e) => {
                                onProjectChange({ ...newProject, topic: e.target.value });
                            }}
                        />
                    </div>
                    {isError ? (
                        <div role="alert" className="border-l-2 border-destructive bg-destructive/5 p-3 text-xs text-muted-foreground">
                            <p className="font-semibold text-foreground">Draft could not be saved</p>
                            <p className="mt-1">{describeQueryError(error)} Your entered title and objective are preserved.</p>
                        </div>
                    ) : null}
                </div>
                <DialogFooter>
                    <Button
                        variant="outline"
                        onClick={() => {
                            onOpenChange(false);
                        }}
                    >
                        Cancel
                    </Button>
                    <Button onClick={onCreate} disabled={!newProject.title.trim() || isPending}>
                        {isPending ? "Saving Draft…" : "Save Draft"}
                    </Button>
                </DialogFooter>
            </DialogContent>
        </Dialog>
    );
}

export function Research() {
    const { id } = useParams();
    const navigate = useNavigate();
    const projectsQuery = useResearchProjects();
    const { isLoading, isError, error, isFetching, refetch } = projectsQuery;
    const projects: unknown = projectsQuery.data;
    const hasProjectList = Array.isArray(projects);
    const projectList = hasProjectList ? (projects as ResearchProjectSummary[]) : [];
    const [searchQuery, setSearchQuery] = useState("");
    const [isCreateModalOpen, setIsCreateModalOpen] = useState(false);
    const createResearchDraft = useCreateResearch();
    const [newProject, setNewProject] = useState({ title: "", topic: "", description: "" });

    if (id) {
        return <ResearchDetail id={id} />;
    }

    const filteredProjects = projectList.filter((p) =>
        p.title.toLowerCase().includes(searchQuery.toLowerCase()) ||
        p.id.toLowerCase().includes(searchQuery.toLowerCase())
    );

    const handleCreate = () => {
        if (!newProject.title.trim() || createResearchDraft.isPending) return;
        createResearchDraft.mutate(newProject, {
            onSuccess: () => {
                setIsCreateModalOpen(false);
                setNewProject({ title: "", topic: "", description: "" });
            }
        });
    };

    return (
        <div className="space-y-6 animate-in fade-in duration-500">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                <div>
                    <h2 className="text-3xl font-bold tracking-tight">Research Drafts</h2>
                    <p className="text-muted-foreground">
                        Legacy draft records only. Use Workflows to launch and monitor live research runs.
                    </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                    <Button asChild variant="outline" className="gap-2">
                        <Link to="/app/workflows">
                            Go to Workflows <ArrowRight aria-hidden="true" className="h-4 w-4" />
                        </Link>
                    </Button>
                    <CreateResearchDraftDialog
                        isOpen={isCreateModalOpen}
                        onOpenChange={(open) => {
                            setIsCreateModalOpen(open);
                            if (!open) createResearchDraft.reset();
                        }}
                        newProject={newProject}
                        onProjectChange={(next) => {
                            setNewProject(next);
                            if (createResearchDraft.isError) createResearchDraft.reset();
                        }}
                        onCreate={handleCreate}
                        isPending={createResearchDraft.isPending}
                        isError={createResearchDraft.isError}
                        error={createResearchDraft.error}
                    />
                </div>
            </div>

            <div className="flex items-center gap-2 max-w-sm">
                <Search aria-hidden="true" className="h-4 w-4 text-muted-foreground absolute ml-3" />
                <Input
                    aria-label="Search research projects"
                    placeholder="Search projects by name or ID..."
                    className="pl-9"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                />
            </div>

            {!isLoading && (isError || !hasProjectList) ? (
                <div className="space-y-4">
                    <WorkbenchStateNotice
                        announcementRole="alert"
                        tone="unavailable"
                        kicker="Drafts status"
                        heading="Research drafts are unavailable"
                        message={
                            isError
                                ? `${describeQueryError(error)} No draft records have been substituted.`
                                : "No response was received for research drafts."
                        }
                    />
                    <Button
                        type="button"
                        variant="outline"
                        disabled={isFetching}
                        onClick={() => void refetch()}
                        className="gap-2"
                    >
                        <RefreshCw
                            aria-hidden="true"
                            className={isFetching ? "h-4 w-4 animate-spin" : "h-4 w-4"}
                        />
                        {isFetching ? "Retrying research drafts…" : "Retry research drafts"}
                    </Button>
                </div>
            ) : (
                <ResearchProjectGrid
                    projects={filteredProjects}
                    isLoading={isLoading}
                    onOpen={(projectId) => {
                        Promise.resolve(navigate(`/app/research/${projectId}`)).catch((navError: unknown) => {
                            console.error("Navigation failed:", navError);
                        });
                    }}
                />
            )}
        </div>
    );
}
