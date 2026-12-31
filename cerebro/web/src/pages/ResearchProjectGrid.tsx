import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Beaker, Clock } from "lucide-react";

export interface ResearchProjectSummary {
    id: string;
    title: string;
    status: string;
    progress: number;
    time?: string;
}

function badgeVariantForStatus(status: string): "default" | "destructive" | "secondary" {
    if (status === "completed") return "default";
    if (status === "failed") return "destructive";
    return "secondary";
}

function badgeClassForStatus(status: string): string {
    if (status === "completed") return "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-none";
    if (status === "running") return "bg-primary/10 text-[hsl(var(--signal-strong))] border-none";
    return "";
}

function progressBarClassForStatus(status: string): string {
    if (status === "completed") return "bg-emerald-500";
    if (status === "failed") return "bg-destructive";
    return "bg-primary";
}

function ResearchProjectCard({
    project,
    onOpen,
}: {
    project: ResearchProjectSummary;
    onOpen: (projectId: string) => void;
}) {
    return (
        <Card
            aria-label={`Open research project ${project.title}`}
            className="cursor-pointer hover:border-primary/50 transition-colors hover:shadow-md"
            onClick={() => {
                onOpen(project.id);
            }}
            onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    onOpen(project.id);
                }
            }}
            role="button"
            tabIndex={0}
        >
            <CardHeader className="pb-3">
                <div className="flex items-start justify-between">
                    <div className="flex items-center gap-3">
                        <div className="h-8 w-8 rounded-md bg-primary/10 flex items-center justify-center">
                            <Beaker className="h-4 w-4 text-primary" />
                        </div>
                        <div>
                            <CardTitle className="text-base">{project.title}</CardTitle>
                            <div className="text-xs text-muted-foreground font-mono mt-0.5">{project.id}</div>
                        </div>
                    </div>
                </div>
            </CardHeader>
            <CardContent>
                <div className="space-y-4">
                    <div className="flex items-center justify-between">
                        <Badge variant={badgeVariantForStatus(project.status)} className={`capitalize ${badgeClassForStatus(project.status)}`}>
                            {project.status}
                        </Badge>
                        <div className="flex items-center text-xs text-muted-foreground gap-1">
                            <Clock className="h-3 w-3" /> {project.time}
                        </div>
                    </div>
                    <div>
                        <div className="flex justify-between mb-1.5 text-xs font-medium">
                            <span className="text-muted-foreground">Progress</span>
                            <span>{project.progress}%</span>
                        </div>
                        <div
                            aria-label={`${project.title} progress`}
                            aria-valuemax={100}
                            aria-valuemin={0}
                            aria-valuenow={project.progress}
                            className="h-1.5 w-full bg-secondary rounded-full overflow-hidden"
                            role="progressbar"
                        >
                            <div
                                className={`h-full transition-all duration-1000 ${progressBarClassForStatus(project.status)}`}
                                style={{ width: `${String(project.progress)}%` }}
                            />
                        </div>
                    </div>
                </div>
            </CardContent>
        </Card>
    );
}

export function ResearchProjectGrid({
    projects,
    isLoading,
    onOpen,
}: {
    projects: readonly ResearchProjectSummary[];
    isLoading: boolean;
    onOpen: (projectId: string) => void;
}) {
    if (isLoading) {
        return (
            <div className="text-center py-12 text-muted-foreground flex flex-col items-center">
                <Beaker className="h-8 w-8 animate-pulse mb-4 text-primary" />
                <p>Loading projects...</p>
            </div>
        );
    }
    return (
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {projects.map((project) => (
                <ResearchProjectCard key={project.id} project={project} onOpen={onOpen} />
            ))}
            {projects.length === 0 && (
                <div className="col-span-full text-center py-12 border rounded-xl border-dashed bg-card/50">
                    <p className="text-muted-foreground">No research drafts found.</p>
                </div>
            )}
        </div>
    );
}
