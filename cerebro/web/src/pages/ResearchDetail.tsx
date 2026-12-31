import { useEffect, useState } from "react";
import { isAxiosError } from "axios";
import { Link, useNavigate } from "react-router-dom";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ArrowLeft, ArrowRight, FileText, RefreshCw, Settings as SettingsIcon, Users } from "lucide-react";
import { useResearchProject } from "@/api/research";
import { wsManager } from "@/api/websocket";
import { WorkbenchStateNotice } from "@/components/runs/WorkbenchStateNotice";
import { describeQueryError } from "@/components/runs/format";

interface ResearchProjectDetail {
    id?: string;
    title: string;
    status?: string;
    progress?: number;
    created_at?: string;
    query?: {
        text?: string;
    };
}

interface ProjectProgressMessage {
    progress_percentage?: number;
}

function DraftOverviewCard({ progress, description }: { progress: number; description: string }) {
    return (
        <Card>
            <CardHeader>
                <CardTitle>Draft Project Status</CardTitle>
                <CardDescription>Saved draft record. Live runs are launched and monitored from Workflows and Runs.</CardDescription>
            </CardHeader>
            <CardContent>
                <div className="space-y-4">
                    <div>
                        <div className="flex justify-between mb-1 text-sm font-medium">
                            <span>Progress</span>
                            <span>{progress}%</span>
                        </div>
                        <div
                            aria-label="Project progress"
                            aria-valuemax={100}
                            aria-valuemin={0}
                            aria-valuenow={progress}
                            className="h-2 w-full bg-secondary rounded-full overflow-hidden"
                            role="progressbar"
                        >
                            <div className="h-full bg-primary transition-all" style={{ width: `${String(progress)}%` }} />
                        </div>
                    </div>
                    <div className="text-sm mt-4">
                        <p className="text-muted-foreground">{description}</p>
                    </div>
                </div>
            </CardContent>
        </Card>
    );
}

function ResearchDetailTabs({ progress, description }: { progress: number; description: string }) {
    return (
        <Tabs defaultValue="overview" className="w-full">
            <TabsList aria-label="Research project sections" className="mb-4">
                <TabsTrigger value="overview">Overview</TabsTrigger>
                <TabsTrigger value="agents">Agents</TabsTrigger>
                <TabsTrigger value="results">Results</TabsTrigger>
                <TabsTrigger value="settings">Settings</TabsTrigger>
            </TabsList>

            <TabsContent value="overview" className="space-y-4">
                <DraftOverviewCard progress={progress} description={description} />
            </TabsContent>

            <TabsContent value="agents">
                <Card>
                    <CardHeader>
                        <CardTitle>Assigned Agents</CardTitle>
                    </CardHeader>
                    <CardContent>
                        <div className="flex flex-col gap-3 text-muted-foreground text-sm p-4 border rounded-lg border-dashed">
                            <div className="flex items-center gap-3">
                                <Users aria-hidden="true" className="h-5 w-5 flex-none" />
                                <span>No live agents are assigned to a draft project. Use Workflows to start a bounded live run.</span>
                            </div>
                            <div>
                                <Button asChild variant="outline" size="sm">
                                    <Link to="/app/workflows">Go to Workflows</Link>
                                </Button>
                            </div>
                        </div>
                    </CardContent>
                </Card>
            </TabsContent>

            <TabsContent value="results">
                <Card>
                    <CardHeader>
                        <CardTitle>Findings & Citations</CardTitle>
                    </CardHeader>
                    <CardContent>
                        <div className="flex items-center gap-3 text-muted-foreground text-sm p-4 border rounded-lg border-dashed">
                            <FileText aria-hidden="true" className="h-5 w-5 flex-none" />
                            No results recorded for this draft. Launch a live run from Workflows to inspect findings and cited passages.
                        </div>
                    </CardContent>
                </Card>
            </TabsContent>

            <TabsContent value="settings">
                <Card>
                    <CardHeader>
                        <CardTitle>Project Settings</CardTitle>
                    </CardHeader>
                    <CardContent>
                        <div className="flex items-center gap-3 text-muted-foreground text-sm p-4 border rounded-lg border-dashed">
                            <SettingsIcon aria-hidden="true" className="h-5 w-5 flex-none" />
                            Draft project settings are not configurable here.
                        </div>
                    </CardContent>
                </Card>
            </TabsContent>
        </Tabs>
    );
}

function isNotFoundError(error: unknown): boolean {
    if (isAxiosError(error)) {
        return error.response?.status === 404;
    }
    if (typeof error === "object" && error !== null && "response" in error) {
        const response = (error as { response?: unknown }).response;
        if (typeof response === "object" && response !== null && "status" in response) {
            return (response as { status?: unknown }).status === 404;
        }
    }
    return false;
}

function ResearchDetailUnavailable({ error, isFetching, onRetry }: { error: unknown; isFetching: boolean; onRetry: () => void }) {
    return (
        <div className="space-y-4 animate-in fade-in duration-500">
            <WorkbenchStateNotice
                announcementRole="alert"
                tone="unavailable"
                kicker="Draft status"
                heading="Research draft is unavailable"
                message={`${describeQueryError(error)} The draft could not be loaded.`}
            />
            <div className="flex flex-wrap items-center gap-2">
                <Button
                    type="button"
                    variant="outline"
                    disabled={isFetching}
                    onClick={onRetry}
                    className="gap-2"
                >
                    <RefreshCw
                        aria-hidden="true"
                        className={isFetching ? "h-4 w-4 animate-spin" : "h-4 w-4"}
                    />
                    {isFetching ? "Retrying research draft…" : "Retry research draft"}
                </Button>
                <Button asChild variant="ghost">
                    <Link to="/app/research">Back to Research Drafts</Link>
                </Button>
            </div>
        </div>
    );
}

export function ResearchDetail({ id }: { id: string }) {
    const navigate = useNavigate();
    const projectQuery = useResearchProject(id);
    const { isLoading, isError, error, isFetching, refetch } = projectQuery;
    const projectDataRaw: unknown = projectQuery.data;
    const projectData = projectDataRaw as ResearchProjectDetail | undefined;
    const [progress, setProgress] = useState(0);
    const [liveStatus, setLiveStatus] = useState<string | null>(null);

    useEffect(() => {
        wsManager.connect();

        const unsubscribe = wsManager.subscribe('progress', (data: ProjectProgressMessage, projectId) => {
            if (projectId !== id) return;
            setProgress(data.progress_percentage ?? 0);
            setLiveStatus('running');
        });

        // Re-sent on every reconnect: the server forgets subscriptions with the socket.
        const unsubscribeOpen = wsManager.onOpen(() => {
            wsManager.send({
                type: "subscription",
                data: { action: "subscribe", project_id: id }
            });
        });

        return () => {
            unsubscribe();
            unsubscribeOpen();
            wsManager.disconnect();
        };
    }, [id]);

    if (isLoading) return <div className="p-8 text-center text-muted-foreground animate-pulse">Loading project details...</div>;
    if (isError) {
        if (isNotFoundError(error)) {
            return <div className="p-8 text-center text-muted-foreground">Project not found</div>;
        }
        return <ResearchDetailUnavailable error={error} isFetching={isFetching} onRetry={() => void refetch()} />;
    }
    if (!projectData) return <div className="p-8 text-center text-muted-foreground">Project not found</div>;

    const project = {
        id: projectData.id ?? id,
        title: projectData.title,
        status: liveStatus ?? projectData.status ?? 'draft',
        progress,
        description: projectData.query?.text ?? "No objective recorded for this draft.",
    };

    return (
        <div className="space-y-6 animate-in fade-in duration-500">
            <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="flex items-center gap-4">
                    <Button
                        aria-label="Back to research projects"
                        variant="ghost"
                        size="icon"
                        onClick={() => {
                            Promise.resolve(navigate("/app/research")).catch((navError: unknown) => {
                                console.error("Navigation failed:", navError);
                            });
                        }}
                    >
                        <ArrowLeft aria-hidden="true" className="h-5 w-5" />
                    </Button>
                    <div>
                        <h2 className="text-3xl font-bold tracking-tight">{project.title}</h2>
                        <div className="flex items-center text-sm text-muted-foreground gap-3 mt-1">
                            <span className="font-mono bg-muted px-1.5 py-0.5 rounded text-xs">{project.id}</span>
                            <Badge variant="secondary" className="capitalize bg-primary/10 text-[hsl(var(--signal-strong))] hover:bg-primary/20">{project.status}</Badge>
                        </div>
                    </div>
                </div>
                <Button asChild variant="outline" className="gap-2">
                    <Link to="/app/workflows">
                        Launch live run in Workflows <ArrowRight aria-hidden="true" className="h-4 w-4" />
                    </Link>
                </Button>
            </div>
            <ResearchDetailTabs progress={project.progress} description={project.description} />
        </div>
    );
}
